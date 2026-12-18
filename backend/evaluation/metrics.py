"""Metrics for each layer: retrieval, decision, generation and system."""

from __future__ import annotations

import re
from statistics import mean

import numpy as np

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?(?![A-Za-z])")


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Share of the top k that are comparable situations (precision-style recall).

    Comparable sets are usually far larger than k, so this is the share of the
    k slots filled with relevant records: 1.0 means every retrieved shot came
    from the same situation bucket.
    """
    if not retrieved_ids or not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    return sum(1 for doc_id in top if doc_id in relevant_ids) / len(top)


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    gains = [1.0 if doc_id in relevant_ids else 0.0 for doc_id in retrieved_ids[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant_ids))))
    return float(dcg / ideal) if ideal else 0.0


def numbers_in(text: str) -> set[str]:
    return {match.rstrip("%") for match in NUMBER.findall(text or "")}


def faithfulness(explanation: str, evidence_text: str) -> float:
    """Share of numbers in the explanation that also appear in the evidence.

    1.0 when the explanation cites no numbers. Percentages and decimals are
    compared as written, so "52.1%" in the explanation needs "52.1" in the
    evidence.
    """
    cited = numbers_in(explanation)
    if not cited:
        return 1.0
    available = numbers_in(evidence_text)
    return sum(1 for number in cited if number in available) / len(cited)


def summarize(results: list[dict]) -> dict:
    """Aggregate per-case results of one recommender into one row of metrics."""
    answered = [r for r in results if r["shot"] != "INSUFFICIENT EVIDENCE"]
    # agreement on cases where held-out data clearly separates the top two options
    decisive = [r for r in answered if r.get("decisive", True)]
    latencies = [r["latency_s"] for r in results]
    summary = {
        "cases": len(results),
        "answered": len(answered),
        "abstention_rate": round(1 - len(answered) / len(results), 4) if results else 0.0,
        "agreement": round(mean(r["correct"] for r in answered), 4) if answered else 0.0,
        "decisive_agreement": round(mean(r["correct"] for r in decisive), 4) if decisive else 0.0,
        "mean_regret": round(mean(r["regret"] for r in answered), 4) if answered else 0.0,
        "brier": round(mean((r["confidence"] - float(r["correct"])) ** 2 for r in answered), 4) if answered else 0.0,
        "faithfulness": round(mean(r["faithfulness"] for r in results), 4) if results else 0.0,
        "latency_p50_s": round(float(np.percentile(latencies, 50)), 4) if latencies else 0.0,
        "latency_p95_s": round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0,
    }
    recalls = [r["recall_at_k"] for r in results if r.get("recall_at_k") is not None]
    if recalls:
        summary["recall_at_k"] = round(mean(recalls), 4)
        summary["ndcg_at_10"] = round(mean(r["ndcg_at_10"] for r in results if r.get("ndcg_at_10") is not None), 4)
    return summary


# kept for the old CLI output
def compute_metrics(results):
    total = len(results)
    valid = sum(1 for r in results if r.get("valid"))
    return {
        "total_cases": total,
        "valid_decisions": valid,
        "rejected_decisions": total - valid,
        "rejection_rate": (total - valid) / total if total else 0.0,
    }
