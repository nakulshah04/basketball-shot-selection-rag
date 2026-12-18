"""Structured retrieval: filter on known buckets, then nearest neighbours on numbers.

Text embeddings treat "1.0 ft" and "3.9 ft" as nearly the same string. Here
each numeric feature is scaled by how much a difference matters (``scales``),
and the distance is a weighted Euclidean distance. Features a record doesn't
have (real NBA shots have no defender distance) are skipped for that record
and cost a fixed penalty, so complete records rank first.
"""

from __future__ import annotations

import numpy as np

from backend.rag.base import Hit

# situation key -> (document field, scale in that field's units)
DEFAULT_FEATURES = {
    "defender_distance_ft": ("defender_distance_ft", 2.0),
    "shot_clock": ("shot_clock_s", 4.0),
    "score_diff": ("score_margin", 6.0),
}
MISSING_PENALTY = 1.0


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


class FeatureKNN:
    name = "feature_knn"

    def __init__(self, features: dict | None = None, filters: tuple[str, ...] = (), player_weight: float = 0.0):
        self.features = features or DEFAULT_FEATURES
        self.filters = filters  # metadata fields that must match exactly, e.g. ("clutch",)
        self.player_weight = player_weight
        self.docs: list[dict] = []

    def add(self, documents: list[dict]) -> "FeatureKNN":
        self.docs += [d for d in documents if d["metadata"].get("doc_type", "shot") == "shot"]
        self.matrix = np.array(
            [[_as_float(d["metadata"].get(field)) for field, _ in self.features.values()] for d in self.docs],
            dtype=np.float64,
        )
        self.scales = np.array([scale for _, scale in self.features.values()])
        self.players = np.array([str(d["metadata"].get("player", "")) for d in self.docs])
        self.games = np.array([str(d["metadata"].get("game_id", "")) for d in self.docs])
        return self

    def search(self, query: str = "", k: int = 5, situation: dict | None = None) -> list[Hit]:
        if not situation:
            from backend.rag.scratch.query_parser import parse_situation
            situation = parse_situation(query)
        target = np.array([_as_float(situation.get(key)) for key in self.features], dtype=np.float64)
        diffs = (self.matrix - target) / self.scales
        known = ~np.isnan(diffs)
        squared = np.where(known, diffs ** 2, 0.0)
        # a feature missing from the record costs a fixed penalty; missing from the query costs nothing
        query_known = ~np.isnan(target)
        squared += np.where(~known & query_known, MISSING_PENALTY, 0.0)
        distance = np.sqrt(squared.sum(axis=1))
        if self.player_weight and situation.get("player"):
            distance += self.player_weight * (self.players != situation["player"])
        mask = np.ones(len(self.docs), dtype=bool)
        for field in self.filters:
            if field in situation:
                values = np.array([d["metadata"].get(field) for d in self.docs], dtype=object)
                mask &= values == situation[field]
        if situation.get("exclude_game_id"):
            # replaying a game: never retrieve shots from the game being replayed
            mask &= self.games != str(situation["exclude_game_id"])
        candidates = np.flatnonzero(mask)
        top = candidates[np.argsort(distance[candidates], kind="stable")[:k]]
        return [
            Hit(self.docs[i]["id"], self.docs[i]["page_content"], self.docs[i]["metadata"],
                float(1.0 / (1.0 + distance[i])), self.name)
            for i in top
        ]
