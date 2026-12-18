"""Replay a recorded game as a stream of decision points.

Each shot becomes an event: the situation just before it (shooter, spot,
defender, clocks, margin) plus what actually happened. The agent never
retrieves shots from the game being replayed.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pandas as pd

from backend.data.schema import load_shots, location_words


def _number(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)


def pick_game(shots: pd.DataFrame, game_id: str | None = None) -> str:
    if game_id:
        return game_id
    latest = shots["game_date"].max()
    return str(shots[shots["game_date"] == latest]["game_id"].iloc[0])


def game_events(shots: pd.DataFrame, game_id: str) -> list[dict]:
    game = shots[shots["game_id"].astype(str) == str(game_id)]
    if game.empty:
        raise ValueError(f"No shots for game {game_id}.")
    game = game.sort_values(["period", "game_clock_s"], ascending=[True, False])
    events = []
    for _, row in game.iterrows():
        defender = _number(row["defender_distance_ft"])
        shot_clock = _number(row["shot_clock_s"])
        margin = _number(row["score_margin"])
        events.append({
            "situation": {
                "player": row["player"],
                "location": location_words(row["zone"], row["side"]),
                # real NBA shots have no defender or shot-clock data: use neutral values
                "defender_distance_ft": defender if defender is not None else 4.0,
                "shot_clock": min(shot_clock, 24.0) if shot_clock is not None else 12.0,
                "score_diff": int(margin) if margin is not None else 0,
                "period": int(row["period"]),
                "game_clock": float(min(row["game_clock_s"], 720)),
                "exclude_game_id": str(game_id),
            },
            "actual": {
                "shot": row["shot_family"],
                "made": bool(row["made"]),
                "action_type": row["action_type"],
                "source_id": str(row["source_id"]),
                "known": {"defender": defender is not None, "shot_clock": shot_clock is not None},
            },
        })
    return events


async def replay_stream(path: Path, game_id: str | None = None, delay: float = 2.0):
    shots = load_shots(path)
    for event in game_events(shots, pick_game(shots, game_id)):
        yield event
        await asyncio.sleep(delay)
