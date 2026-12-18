"""Turn canonical shot rows (and optional tracking splits) into corpus documents.

Two kinds of document go into the JSONL corpus:

* ``shot``: one recorded attempt, written as a sentence plus canonical
  metadata. Fields the source doesn't have are left out of the sentence
  rather than guessed.
* ``stat_card``: one tracking split (league or player) by defender distance or
  shot-clock range, with makes and attempts for twos and threes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import get_settings
from backend.data.ingest_nba_shots import canonicalize_shots
from backend.data.schema import add_buckets, load_shots, validate

settings = get_settings()


def _clean(value: Any) -> Any:
    """Chroma metadata accepts str, int, float and bool only, never NaN or None."""
    if value is None:
        return "unknown"
    if isinstance(value, float) and math.isnan(value):
        return "unknown"
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _format_clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def shot_sentence(row: pd.Series) -> str:
    parts = [f"{row['player']} attempted a {row['shot_family']} ({row['action_type']}) "
             f"from {row['zone']}, {row['side']} side, {int(row['shot_distance_ft'])} ft from the rim"]
    if not pd.isna(row.get("defender_distance_ft")):
        parts.append(f"closest defender {row['defender_distance_ft']:.1f} ft ({row['defender_bucket']})")
    if not pd.isna(row.get("shot_clock_s")):
        parts.append(f"{row['shot_clock_s']:.0f} s on the shot clock ({row['shot_clock_bucket']})")
    if not pd.isna(row.get("score_margin")):
        parts.append(f"score margin {int(row['score_margin']):+d} ({row['margin_bucket']})")
    parts.append(f"period {int(row['period'])} with {_format_clock(row['game_clock_s'])} left")
    result = "made" if row["made"] else "missed"
    return "; ".join(parts) + f". The shot was {result} (record {row['source_id']}, {row['source']})."


def row_to_document(row: pd.Series) -> dict[str, Any]:
    metadata = {key: _clean(row[key]) for key in row.index}
    metadata["doc_type"] = "shot"
    return {"id": str(row["source_id"]), "page_content": shot_sentence(row), "metadata": metadata}


def split_to_document(row: pd.Series, season: str) -> dict[str, Any]:
    kind = "closest defender" if row["split_kind"] == "defender" else "shot clock"
    fg2 = row["fg2m"] / row["fg2a"] if row["fg2a"] else float("nan")
    fg3 = row["fg3m"] / row["fg3a"] if row["fg3a"] else float("nan")
    who = "League-wide" if row["scope"] == "league" else row["player"]
    text = (
        f"{who}, {season}, {kind} {row['bucket']}: twos {int(row['fg2m'])}/{int(row['fg2a'])} "
        f"({fg2:.1%}), threes {int(row['fg3m'])}/{int(row['fg3a'])} ({fg3:.1%})."
    )
    doc_id = f"split-{season}-{row['scope']}-{row['player_id']}-{row['split_kind']}-{row['bucket']}"
    metadata = {key: _clean(row[key]) for key in row.index}
    metadata.update({"doc_type": "stat_card", "season": season, "source": f"NBA Stats tracking, {season}"})
    return {"id": doc_id, "page_content": text, "metadata": metadata}


def load_any_shots(path: Path, season: str = "unknown") -> pd.DataFrame:
    """Read a canonical CSV, or a raw NBA shot-chart CSV and canonicalize it."""
    header = pd.read_csv(path, nrows=0).columns
    if "SHOT_ZONE_BASIC" in header:
        return validate(canonicalize_shots(pd.read_csv(path, dtype={"GAME_ID": str}), season))
    return load_shots(path)


def build_documents(shots: pd.DataFrame, splits: pd.DataFrame | None = None, season: str = "unknown") -> list[dict]:
    shots = add_buckets(shots)
    documents = [row_to_document(row) for _, row in shots.iterrows()]
    if splits is not None:
        documents += [split_to_document(row, season) for _, row in splits.iterrows()]
    return documents


def build_corpus(input_path: Path, output_path: Path, splits_path: Path | None = None, season: str = "unknown") -> int:
    shots = load_any_shots(input_path, season)
    splits = pd.read_csv(splits_path) if splits_path else None
    documents = build_documents(shots, splits, season)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document) + "\n")
    return len(documents)


def load_corpus(path: Path | None = None) -> list[dict]:
    path = path or settings.shot_corpus_jsonl
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=settings.shot_data_csv)
    parser.add_argument("--splits", type=Path, default=None, help="Tracking splits CSV from the ingest step.")
    parser.add_argument("--season", default="unknown")
    parser.add_argument("--output", type=Path, default=settings.shot_corpus_jsonl)
    args = parser.parse_args()
    count = build_corpus(args.input, args.output, args.splits, args.season)
    print(f"Created {count:,} corpus records at {args.output}")


if __name__ == "__main__":
    main()
