"""Held-out evaluation cases built from recorded shots.

Older games form the corpus; newer games become the test set. Test shots are
grouped into situation buckets, and each bucket is labeled with the empirical
points per shot of every option. The best option in held-out games is the
ground truth a recommender is scored against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from backend.data.schema import SHOT_OPTIONS, add_buckets

SITUATION_KEYS = ("defender_bucket", "shot_clock_bucket")

# a representative point inside each bucket, used to build the test situation
DEFENDER_MIDPOINT = {"0-2 ft": 1.0, "2-4 ft": 3.0, "4-6 ft": 5.0, "6+ ft": 8.0, "unknown": 4.0}
SHOT_CLOCK_MIDPOINT = {"24-22": 23.0, "22-18": 20.0, "18-15": 16.5, "15-7": 11.0, "7-4": 5.5, "4-0": 2.0, "unknown": 12.0}
MARGIN_MIDPOINT = {"down 4+": -6, "down 1-3": -2, "tied": 0, "up 1-3": 2, "up 4+": 6, "unknown": 0}


@dataclass
class EvalCase:
    case_id: str
    situation: dict
    bucket: dict
    best_shot: str
    points_per_shot: dict[str, float]
    attempts: dict[str, int]
    comparable_ids: set[str] = field(default_factory=set)
    decisive: bool = True  # the best option beats the runner-up beyond noise


def split_by_date(shots: pd.DataFrame, test_fraction: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split on game date so no game appears on both sides."""
    dates = sorted(shots["game_date"].unique())
    cutoff = dates[int(len(dates) * (1 - test_fraction))]
    train = shots[shots["game_date"] < cutoff]
    test = shots[shots["game_date"] >= cutoff]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build_cases(
    train: pd.DataFrame,
    test: pd.DataFrame,
    min_attempts: int = 15,
    keys: tuple[str, ...] = SITUATION_KEYS,
) -> list[EvalCase]:
    """One case per situation bucket where every option has enough held-out attempts."""
    train = add_buckets(train)
    test = add_buckets(test)
    cases = []
    for bucket_values, group in test.groupby(list(keys)):
        bucket = dict(zip(keys, bucket_values))
        stats = group.groupby("shot_family")["points"].agg(["mean", "count"])
        if not all(option in stats.index and stats.loc[option, "count"] >= min_attempts for option in SHOT_OPTIONS):
            continue
        pps = {option: round(float(stats.loc[option, "mean"]), 4) for option in SHOT_OPTIONS}
        attempts = {option: int(stats.loc[option, "count"]) for option in SHOT_OPTIONS}
        mask = pd.Series(True, index=train.index)
        for key, value in bucket.items():
            mask &= train[key] == value
        situation = {
            "shot_clock": SHOT_CLOCK_MIDPOINT[bucket.get("shot_clock_bucket", "unknown")],
            "score_diff": MARGIN_MIDPOINT[bucket.get("margin_bucket", "unknown")],
            "defender_distance_ft": DEFENDER_MIDPOINT[bucket.get("defender_bucket", "unknown")],
            "location": "top of key",
        }
        case_id = "|".join(str(v) for v in bucket_values)
        ranked = sorted(SHOT_OPTIONS, key=pps.get, reverse=True)
        variance = group.groupby("shot_family")["points"].var()
        se = (variance[ranked[0]] / attempts[ranked[0]] + variance[ranked[1]] / attempts[ranked[1]]) ** 0.5
        decisive = bool(pps[ranked[0]] - pps[ranked[1]] > 1.645 * se)
        cases.append(EvalCase(
            case_id=case_id,
            situation=situation,
            bucket=bucket,
            best_shot=max(pps, key=pps.get),
            points_per_shot=pps,
            attempts=attempts,
            comparable_ids=set(train.loc[mask, "source_id"].astype(str)),
            decisive=decisive,
        ))
    return cases
