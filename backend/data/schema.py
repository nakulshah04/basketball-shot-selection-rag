"""Canonical shot schema shared by every data source.

Every source (the synthetic fixture, the NBA shot chart, play-by-play) is
converted into these columns before it reaches the corpus, the retrievers or
the evaluation harness. Units are feet and seconds throughout.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

CANONICAL_COLUMNS = [
    "source",
    "source_id",
    "game_id",
    "game_date",
    "season",
    "player_id",
    "player",
    "period",
    "game_clock_s",  # seconds left in the period
    "shot_clock_s",  # seconds left on the shot clock (NaN when unknown)
    "score_margin",  # shooting team's score minus opponent's, before the shot
    "zone",  # NBA SHOT_ZONE_BASIC name
    "side",  # left / center / right / backcourt
    "shot_family",  # one of SHOT_OPTIONS
    "shot_value",  # 2 or 3
    "shot_distance_ft",
    "defender_distance_ft",  # closest defender (NaN when unknown)
    "action_type",
    "made",
]

# The decision space: attack the paint, pull up from midrange, or shoot a three.
SHOT_OPTIONS = ("LAYUP", "MIDRANGE", "3PT")
SHOT_POINTS = {"LAYUP": 2, "MIDRANGE": 2, "3PT": 3}

ZONE_TO_FAMILY = {
    "Restricted Area": "LAYUP",
    "In The Paint (Non-RA)": "LAYUP",
    "Mid-Range": "MIDRANGE",
    "Left Corner 3": "3PT",
    "Right Corner 3": "3PT",
    "Above the Break 3": "3PT",
    "Backcourt": "3PT",
}

AREA_TO_SIDE = {
    "Left Side(L)": "left",
    "Left Side Center(LC)": "left",
    "Center(C)": "center",
    "Right Side Center(RC)": "right",
    "Right Side(R)": "right",
    "Back Court(BC)": "backcourt",
}

METERS_TO_FEET = 3.28084

# Buckets match the NBA tracking dashboards so per-shot rows and the
# aggregated "stat cards" can be compared directly.
DEFENDER_BUCKETS = (
    (0.0, 2.0, "0-2 ft"),
    (2.0, 4.0, "2-4 ft"),
    (4.0, 6.0, "4-6 ft"),
    (6.0, math.inf, "6+ ft"),
)
NBA_DEFENDER_RANGES = {
    "0-2 ft": "0-2 Feet - Very Tight",
    "2-4 ft": "2-4 Feet - Tight",
    "4-6 ft": "4-6 Feet - Open",
    "6+ ft": "6+ Feet - Wide Open",
}

SHOT_CLOCK_BUCKETS = (
    (22.0, 24.0, "24-22"),
    (18.0, 22.0, "22-18"),
    (15.0, 18.0, "18-15"),
    (7.0, 15.0, "15-7"),
    (4.0, 7.0, "7-4"),
    (0.0, 4.0, "4-0"),
)
NBA_SHOT_CLOCK_RANGES = {
    "24-22": "24-22",
    "22-18": "22-18 Very Early",
    "18-15": "18-15 Early",
    "15-7": "15-7 Average",
    "7-4": "7-4 Late",
    "4-0": "4-0 Very Late",
}

# Words the dashboard and free-text queries use for where the ball is.
LOCATION_ALIASES = {
    "paint": ("center", "In The Paint (Non-RA)"),
    "restricted area": ("center", "Restricted Area"),
    "rim": ("center", "Restricted Area"),
    "top of key": ("center", "Above the Break 3"),
    "top of the key": ("center", "Above the Break 3"),
    "left wing": ("left", "Above the Break 3"),
    "right wing": ("right", "Above the Break 3"),
    "left corner": ("left", "Left Corner 3"),
    "right corner": ("right", "Right Corner 3"),
    "left elbow": ("left", "Mid-Range"),
    "right elbow": ("right", "Mid-Range"),
    "free throw line": ("center", "Mid-Range"),
    "left baseline": ("left", "Mid-Range"),
    "right baseline": ("right", "Mid-Range"),
}


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def defender_bucket(feet: float | None) -> str:
    if _is_missing(feet):
        return "unknown"
    for low, high, label in DEFENDER_BUCKETS:
        if low <= feet < high:
            return label
    return DEFENDER_BUCKETS[-1][2]


def shot_clock_bucket(seconds: float | None) -> str:
    if _is_missing(seconds):
        return "unknown"
    if seconds >= 24:
        return "24-22"
    for low, high, label in SHOT_CLOCK_BUCKETS:
        if low <= seconds < high:
            return label
    return "4-0"


def margin_bucket(margin: float | None) -> str:
    if _is_missing(margin):
        return "unknown"
    if margin <= -4:
        return "down 4+"
    if margin < 0:
        return "down 1-3"
    if margin == 0:
        return "tied"
    if margin <= 3:
        return "up 1-3"
    return "up 4+"


def is_clutch(period: float | None, game_clock_s: float | None, margin: float | None) -> bool:
    """NBA definition: last 5 minutes of the 4th quarter or overtime, within 5 points."""
    if _is_missing(period) or _is_missing(game_clock_s) or _is_missing(margin):
        return False
    return period >= 4 and game_clock_s <= 300 and abs(margin) <= 5


def resolve_location(location: str) -> tuple[str, str]:
    """Map a free-text location to (side, NBA zone). Unknown words keep side unknown."""
    key = location.strip().lower()
    if key in LOCATION_ALIASES:
        return LOCATION_ALIASES[key]
    for alias, value in LOCATION_ALIASES.items():
        if alias in key:
            return value
    return ("unknown", location)


def add_buckets(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the situation bucket columns used by retrieval and evaluation."""
    frame = frame.copy()
    frame["defender_bucket"] = frame["defender_distance_ft"].map(defender_bucket)
    frame["shot_clock_bucket"] = frame["shot_clock_s"].map(shot_clock_bucket)
    frame["margin_bucket"] = frame["score_margin"].map(margin_bucket)
    frame["clutch"] = [
        is_clutch(p, c, m)
        for p, c, m in zip(frame["period"], frame["game_clock_s"], frame["score_margin"])
    ]
    frame["points"] = frame["made"].astype(int) * frame["shot_value"].astype(int)
    return frame


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    """Check that a frame follows the canonical schema and return it ordered."""
    missing = [column for column in CANONICAL_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing canonical columns: {missing}")
    unknown = set(frame["shot_family"].unique()) - set(SHOT_OPTIONS)
    if unknown:
        raise ValueError(f"Unknown shot families: {sorted(unknown)}")
    frame = frame[CANONICAL_COLUMNS].copy()
    frame["made"] = frame["made"].astype(bool)
    return frame


def load_shots(path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"game_id": str, "source_id": str})
    return validate(frame)


def location_words(zone: str, side: str) -> str:
    """The inverse of ``resolve_location``: an NBA zone and side as dashboard words."""
    if zone == "Restricted Area":
        return "rim"
    if zone == "In The Paint (Non-RA)":
        return "paint"
    if zone == "Mid-Range":
        return {"left": "left elbow", "right": "right elbow"}.get(side, "free throw line")
    if zone in ("Left Corner 3", "Right Corner 3"):
        return "left corner" if zone.startswith("Left") else "right corner"
    return {"left": "left wing", "right": "right wing"}.get(side, "top of key")
