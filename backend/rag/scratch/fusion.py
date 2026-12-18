"""Reciprocal rank fusion: combine ranked lists without comparing their scores.

RRF(d) = sum over lists of 1 / (c + rank of d in that list). BM25 scores,
cosine similarities and kNN distances live on different scales; ranks don't.
"""

from __future__ import annotations

from collections import defaultdict

from backend.rag.base import Hit


def reciprocal_rank_fusion(ranked_lists: list[list[Hit]], c: int = 60, weights: list[float] | None = None) -> list[Hit]:
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, Hit] = {}
    for weight, hits in zip(weights, ranked_lists):
        for rank, hit in enumerate(hits, start=1):
            scores[hit.id] += weight / (c + rank)
            first_seen.setdefault(hit.id, hit)
    fused = sorted(scores, key=lambda doc_id: -scores[doc_id])
    return [
        Hit(doc_id, first_seen[doc_id].text, first_seen[doc_id].metadata, scores[doc_id], "hybrid_rrf")
        for doc_id in fused
    ]


class HybridRetriever:
    """Run several retrievers, over-fetch from each, fuse with RRF."""

    name = "hybrid"

    def __init__(self, retrievers: list, weights: list[float] | None = None, fetch: int = 200):
        self.retrievers = retrievers
        self.weights = weights
        self.fetch = fetch

    def search(self, query: str, k: int = 5, situation: dict | None = None) -> list[Hit]:
        lists = [r.search(query, k=max(k, self.fetch), situation=situation) for r in self.retrievers]
        return reciprocal_rank_fusion(lists, weights=self.weights)[:k]
