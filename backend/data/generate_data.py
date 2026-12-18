"""Synthetic shot fixture with a known, planted signal.

Unlike real NBA public data, every synthetic row carries defender distance and
shot clock. The make probability depends on them through a simple model, so
the "right" answer for any situation is known and the retrieval and evaluation
code can be tested against it. It is still a development fixture: never
present it as historical data.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from backend.data.schema import CANONICAL_COLUMNS, SHOT_POINTS

SOURCE = "synthetic development fixture"

# (player, offsets by family): shooters gain on threes, slashers at the rim.
PLAYERS = [
    ("Synthetic Shooter", {"LAYUP": -0.04, "MIDRANGE": 0.03, "3PT": 0.05}),
    ("Synthetic Slasher", {"LAYUP": 0.06, "MIDRANGE": -0.02, "3PT": -0.05}),
    ("Synthetic Big", {"LAYUP": 0.08, "MIDRANGE": -0.06, "3PT": -0.10}),
    ("Synthetic Guard", {"LAYUP": 0.00, "MIDRANGE": 0.04, "3PT": 0.01}),
    ("Synthetic Wing", {"LAYUP": 0.01, "MIDRANGE": 0.00, "3PT": 0.02}),
]

FAMILY_ZONES = {
    "LAYUP": [("Restricted Area", "center", 0.7), ("In The Paint (Non-RA)", "center", 0.3)],
    "MIDRANGE": [("Mid-Range", "left", 0.35), ("Mid-Range", "center", 0.3), ("Mid-Range", "right", 0.35)],
    "3PT": [
        ("Left Corner 3", "left", 0.15),
        ("Right Corner 3", "right", 0.15),
        ("Above the Break 3", "left", 0.25),
        ("Above the Break 3", "center", 0.2),
        ("Above the Break 3", "right", 0.25),
    ],
}

ACTIONS = {
    "LAYUP": ["Driving Layup Shot", "Layup Shot", "Dunk Shot", "Floating Jump shot"],
    "MIDRANGE": ["Pullup Jump shot", "Jump Shot", "Turnaround Fadeaway shot"],
    "3PT": ["Jump Shot", "Pullup Jump shot", "Step Back Jump shot"],
}


def make_probability(family: str, defender_ft: float, shot_clock_s: float, player_offset: float) -> float:
    """The planted model.

    Space helps threes most, a late shot clock hurts drives most, so each
    option is the best one somewhere: tight and early -> LAYUP, open -> 3PT,
    tight and late -> MIDRANGE.
    """
    space = min(defender_ft, 8.0) - 3.0
    late = 1.0 if shot_clock_s < 4 else 0.0
    if family == "LAYUP":
        p = 0.60 + 0.015 * space - 0.25 * late
    elif family == "MIDRANGE":
        p = 0.42 + 0.02 * space - 0.02 * late
    else:
        p = 0.35 + 0.045 * space - 0.04 * late
    return float(np.clip(p + player_offset, 0.05, 0.95))


def expected_points(family: str, defender_ft: float, shot_clock_s: float, player_offset: float = 0.0) -> float:
    return SHOT_POINTS[family] * make_probability(family, defender_ft, shot_clock_s, player_offset)


def generate(n: int = 12000, games: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    season_start = date(2024, 10, 22)
    game_dates = sorted(season_start + timedelta(days=int(d)) for d in rng.integers(0, 170, games))
    rows = []
    for i in range(n):
        game_index = int(rng.integers(0, games))
        player_index = int(rng.integers(0, len(PLAYERS)))
        player, offsets = PLAYERS[player_index]
        family = str(rng.choice(["LAYUP", "MIDRANGE", "3PT"], p=[0.38, 0.22, 0.40]))
        zones = FAMILY_ZONES[family]
        zone_index = int(rng.choice(len(zones), p=[z[2] for z in zones]))
        zone, side, _ = zones[zone_index]
        defender_ft = float(np.round(rng.gamma(2.2, 1.7), 1))
        shot_clock_s = float(np.round(rng.uniform(0.5, 24.0), 1))
        period = int(rng.choice([1, 2, 3, 4, 5], p=[0.25, 0.25, 0.25, 0.23, 0.02]))
        game_clock_s = int(rng.integers(1, 720 if period <= 4 else 300))
        margin = int(np.clip(np.round(rng.normal(0, 9)), -30, 30))
        p = make_probability(family, defender_ft, shot_clock_s, offsets[family])
        distance = {
            "LAYUP": rng.integers(0, 9),
            "MIDRANGE": rng.integers(9, 22),
            "3PT": rng.integers(22, 27) if "Corner" not in zone else 22,
        }[family]
        rows.append({
            "source": SOURCE,
            "source_id": f"syn-{i:06d}",
            "game_id": f"SYN{game_index:05d}",
            "game_date": game_dates[game_index].isoformat(),
            "season": "synthetic",
            "player_id": 900 + player_index,
            "player": player,
            "period": period,
            "game_clock_s": game_clock_s,
            "shot_clock_s": shot_clock_s,
            "score_margin": margin,
            "zone": zone,
            "side": side,
            "shot_family": family,
            "shot_value": SHOT_POINTS[family],
            "shot_distance_ft": int(distance),
            "defender_distance_ft": defender_ft,
            "action_type": str(rng.choice(ACTIONS[family])),
            "made": bool(rng.random() < p),
        })
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("backend/data/shot_data.csv"))
    args = parser.parse_args()
    frame = generate(args.rows, seed=args.seed)
    frame.to_csv(args.output, index=False)
    print(f"Generated {len(frame):,} synthetic rows at {args.output}")


if __name__ == "__main__":
    main()
