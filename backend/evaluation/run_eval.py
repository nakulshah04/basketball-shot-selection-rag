"""Offline evaluation harness.

    python -m backend.evaluation.run_eval --recommenders league_best,feature_knn
    LLM_MODE=stub python -m backend.evaluation.run_eval --recommenders agent

Builds held-out cases from the shot data, runs each recommender on every
case, writes one JSONL file per run to ``eval_runs/`` and prints a comparison
with the previous run.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.config import get_settings
from backend.data.schema import SHOT_OPTIONS, load_shots
from backend.evaluation.dataset import build_cases, split_by_date
from backend.evaluation.metrics import faithfulness, ndcg_at_k, recall_at_k, summarize
from backend.evaluation.recommenders import LeagueBest, RetrievalVote

settings = get_settings()


def build_recommenders(names: list[str], train, k: int):
    """Recommenders by name. Later phases register more in ``registry``."""
    from backend.evaluation.registry import REGISTRY

    built = []
    for name in names:
        if name == "league_best":
            built.append(LeagueBest(train))
        elif name == "dense_vote":
            from backend.rag.retriever import ChromaRetriever
            built.append(RetrievalVote(ChromaRetriever(), k=k, name="dense_vote"))
        elif name in REGISTRY:
            built.append(REGISTRY[name](train, k))
        else:
            raise SystemExit(f"Unknown recommender {name!r}. Known: league_best, dense_vote, {', '.join(REGISTRY)}")
    return built


def evaluate(recommender, cases, k: int) -> list[dict]:
    results = []
    for case in cases:
        started = time.perf_counter()
        rec = recommender.recommend(case.situation)
        latency = time.perf_counter() - started
        best_pps = case.points_per_shot[case.best_shot]
        answered = rec.shot in SHOT_OPTIONS
        result = {
            "recommender": recommender.name,
            "case_id": case.case_id,
            "best_shot": case.best_shot,
            "decisive": case.decisive,
            "shot": rec.shot,
            "correct": rec.shot == case.best_shot,
            "regret": round(best_pps - case.points_per_shot[rec.shot], 4) if answered else None,
            "confidence": float(rec.confidence),
            "faithfulness": faithfulness(rec.explanation, rec.evidence_text),
            "latency_s": round(latency, 4),
            "points_per_shot": case.points_per_shot,
            "expected_points": rec.expected_points,
            "explanation": rec.explanation,
        }
        if rec.retrieved_ids:
            result["recall_at_k"] = recall_at_k(rec.retrieved_ids, case.comparable_ids, k)
            result["ndcg_at_10"] = ndcg_at_k(rec.retrieved_ids, case.comparable_ids, 10)
        results.append(result)
    return results


def previous_summaries(runs_dir: Path) -> dict:
    runs = sorted(runs_dir.glob("*.jsonl"))
    if not runs:
        return {}
    summaries = {}
    for line in runs[-1].read_text().splitlines():
        row = json.loads(line)
        if row.get("type") == "summary":
            summaries[row["recommender"]] = row
    return summaries


def print_table(summaries: dict, previous: dict) -> None:
    columns = ["agreement", "decisive_agreement", "mean_regret", "brier", "faithfulness", "abstention_rate", "recall_at_k", "latency_p95_s"]
    print(f"\n{'recommender':<18}" + "".join(f"{c[:15]:>16}" for c in columns))
    for name, summary in summaries.items():
        cells = []
        for column in columns:
            value = summary.get(column)
            if value is None:
                cells.append(f"{'-':>16}")
                continue
            before = previous.get(name, {}).get(column)
            delta = f" ({value - before:+.3f})" if isinstance(before, (int, float)) else ""
            cells.append(f"{value:.3f}{delta}".rjust(16))
        print(f"{name:<18}" + "".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=settings.shot_data_csv)
    parser.add_argument("--synthetic", type=int, default=None,
                        help="Generate N synthetic rows instead of reading --data (bigger buckets, steadier labels).")
    parser.add_argument("--recommenders", default="league_best")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--min-attempts", type=int, default=15)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N cases.")
    parser.add_argument("--runs-dir", type=Path, default=settings.eval_runs_dir)
    args = parser.parse_args()

    if args.synthetic:
        from backend.data.generate_data import generate
        shots = generate(n=args.synthetic)
        args.data = Path(f"synthetic:{args.synthetic}")
    else:
        shots = load_shots(args.data)
    train, test = split_by_date(shots)
    cases = build_cases(train, test, min_attempts=args.min_attempts)[: args.limit]
    if not cases:
        raise SystemExit("No evaluation cases: lower --min-attempts or use more data.")
    decisive = sum(case.decisive for case in cases)
    print(f"{len(train):,} training shots, {len(test):,} held-out shots, {len(cases)} cases ({decisive} decisive)")

    previous = previous_summaries(args.runs_dir)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.runs_dir / f"{stamp}.jsonl"
    summaries = {}
    with out_path.open("w", encoding="utf-8") as out:
        for recommender in build_recommenders(args.recommenders.split(","), train, args.k):
            results = evaluate(recommender, cases, args.k)
            for result in results:
                out.write(json.dumps({"type": "case", **result}) + "\n")
            summary = summarize(results)
            summaries[recommender.name] = summary
            out.write(json.dumps({"type": "summary", "recommender": recommender.name,
                                  "data": str(args.data), "k": args.k, **summary}) + "\n")
    print_table(summaries, previous)
    print(f"\nSaved run to {out_path}")


if __name__ == "__main__":
    main()
