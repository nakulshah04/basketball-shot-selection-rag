"""Anything that turns a game situation into a shot recommendation.

Every recommender returns the same shape, so the harness can score baselines,
hand-built retrievers and the full LLM agent side by side.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd

from backend.data.schema import SHOT_OPTIONS, SHOT_POINTS, add_buckets


@dataclass
class Recommendation:
    shot: str
    confidence: float
    explanation: str = ""
    evidence_text: str = ""
    retrieved_ids: list[str] = field(default_factory=list)
    expected_points: dict[str, float] = field(default_factory=dict)


class Recommender(Protocol):
    name: str

    def recommend(self, situation: dict) -> Recommendation: ...


class LeagueBest:
    """Always the option with the best points per shot across all training data."""

    name = "league_best"

    def __init__(self, train: pd.DataFrame):
        train = add_buckets(train)
        pps = train.groupby("shot_family")["points"].mean()
        self.expected = {option: round(float(pps.get(option, 0.0)), 3) for option in SHOT_OPTIONS}
        self.best = max(self.expected, key=self.expected.get)

    def recommend(self, situation: dict) -> Recommendation:
        return Recommendation(
            shot=self.best,
            confidence=0.5,
            explanation=f"{self.best} has the highest league-wide points per shot.",
            expected_points=self.expected,
        )


class RetrievalVote:
    """Estimate points per shot from the k retrieved attempts, then pick the best.

    This is what the original agent effectively did: a handful of nearest
    sentences standing in for a statistical estimate.
    """

    def __init__(self, retriever, k: int = 5, name: str = "retrieval_vote"):
        self.retriever = retriever
        self.k = k
        self.name = name

    def recommend(self, situation: dict) -> Recommendation:
        from backend.api.schemas import GameSituation

        query = GameSituation(**situation).to_query()
        hits = self.retriever.search(query, k=self.k, situation=situation)
        totals = {option: [0, 0] for option in SHOT_OPTIONS}
        for hit in hits:
            family = hit.metadata.get("shot_family")
            if family in totals:
                totals[family][0] += SHOT_POINTS[family] * int(bool(hit.metadata.get("made")))
                totals[family][1] += 1
        expected = {o: (pts / n if n else 0.0) for o, (pts, n) in totals.items()}
        seen = [o for o, (_, n) in totals.items() if n]
        if not seen:
            return Recommendation("INSUFFICIENT EVIDENCE", 0.0, retrieved_ids=[h.id for h in hits])
        best = max(seen, key=lambda o: expected[o])
        return Recommendation(
            shot=best,
            confidence=min(1.0, totals[best][1] / max(1, len(hits))),
            evidence_text="\n".join(h.text for h in hits),
            retrieved_ids=[h.id for h in hits],
            expected_points=expected,
        )
