"""Download source-traceable NBA data and convert it to the canonical schema.

Three NBA Stats endpoints (through ``nba_api``) feed the corpus:

* ``shotchartdetail``: every field-goal attempt with zone, distance, period
  and game clock.
* ``playbyplayv3``: joined on game and event number to add the score margin
  before each shot.
* ``leaguedashteamptshot`` / ``leaguedashplayerptshot``: tracking splits by
  closest-defender distance and shot-clock range. Public data only has these
  as aggregates, so they are stored separately as "stat cards".

NBA Stats is undocumented and rate-limited, so everything is downloaded once
into versioned CSV snapshots, never called while the app runs.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd

from backend.data.schema import (
    AREA_TO_SIDE,
    CANONICAL_COLUMNS,
    NBA_DEFENDER_RANGES,
    NBA_SHOT_CLOCK_RANGES,
    ZONE_TO_FAMILY,
)

SPLIT_COLUMNS = [
    "scope", "player_id", "player", "split_kind", "bucket",
    "fg2m", "fg2a", "fg3m", "fg3a",
]


def _endpoints():
    try:
        from nba_api.stats import endpoints
    except ImportError as exc:  # pragma: no cover - exercised by the CLI
        raise RuntimeError("Install requirements before downloading NBA data.") from exc
    return endpoints


def download_shots(season: str) -> pd.DataFrame:
    """League-wide regular-season field-goal attempts from the shot chart."""
    response = _endpoints().ShotChartDetail(
        team_id=0, player_id=0, context_measure_simple="FGA",
        season_nullable=season, season_type_all_star="Regular Season", timeout=30,
    )
    shots = response.get_data_frames()[0]
    if shots.empty:
        raise RuntimeError(f"NBA Stats returned no shot attempts for {season}.")
    return shots


def download_play_by_play(game_ids: list[str], cache_dir: Path, sleep: float = 0.6) -> pd.DataFrame:
    """Play-by-play for each game, cached per game so reruns resume where they stopped."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for game_id in game_ids:
        cached = cache_dir / f"{game_id}.csv"
        if cached.exists():
            frames.append(pd.read_csv(cached, dtype={"gameId": str}))
            continue
        actions = _endpoints().PlayByPlayV3(game_id=game_id, timeout=30).get_data_frames()[0]
        actions.to_csv(cached, index=False)
        frames.append(actions)
        time.sleep(sleep)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_iso_clock(value) -> float:
    """``PT11M43.00S`` -> 703.0 seconds left in the period."""
    match = re.match(r"PT(?:(\d+)M)?(?:([\d.]+)S)?", str(value))
    if not match:
        return float("nan")
    minutes = float(match.group(1) or 0)
    seconds = float(match.group(2) or 0)
    return minutes * 60 + seconds


def margins_from_play_by_play(actions: pd.DataFrame) -> pd.DataFrame:
    """Score margin before every action, from the shooting team's point of view.

    Returns one row per action with gameId, actionNumber, period, clock_s,
    personId and margin_before.
    """
    if actions.empty:
        return pd.DataFrame(columns=["gameId", "actionNumber", "period", "clock_s", "personId", "margin_before"])
    frame = actions.copy()
    frame["gameId"] = frame["gameId"].astype(str).str.zfill(10)
    frame = frame.sort_values(["gameId", "actionNumber"])
    for column in ("scoreHome", "scoreAway"):
        frame[column] = pd.to_numeric(frame[column].replace("", pd.NA), errors="coerce")
        # scores are only written on scoring plays: carry them forward, then
        # shift so each action sees the score *before* it happened
        frame[column] = frame.groupby("gameId")[column].ffill()
        frame[column] = frame.groupby("gameId")[column].shift(1).fillna(0)
    home_margin = frame["scoreHome"] - frame["scoreAway"]
    is_home = frame.get("location", pd.Series("", index=frame.index)).astype(str).str.lower().eq("h")
    frame["margin_before"] = home_margin.where(is_home, -home_margin)
    frame["clock_s"] = frame["clock"].map(parse_iso_clock)
    return frame[["gameId", "actionNumber", "period", "clock_s", "personId", "margin_before"]]


def canonicalize_shots(shots: pd.DataFrame, season: str, margins: pd.DataFrame | None = None) -> pd.DataFrame:
    """Convert a raw shot-chart frame to the canonical schema.

    Shot clock and defender distance are not in the public shot chart, so they
    stay NaN here: the tracking splits carry that signal as aggregates.
    """
    frame = shots.copy()
    frame["GAME_ID"] = frame["GAME_ID"].astype(str).str.zfill(10)
    frame["game_clock_s"] = frame["MINUTES_REMAINING"] * 60 + frame["SECONDS_REMAINING"]
    frame["score_margin"] = float("nan")
    if margins is not None and not margins.empty:
        by_event = margins.rename(columns={"gameId": "GAME_ID", "actionNumber": "GAME_EVENT_ID"})
        frame = frame.merge(by_event[["GAME_ID", "GAME_EVENT_ID", "margin_before"]],
                            on=["GAME_ID", "GAME_EVENT_ID"], how="left")
        # fallback when event numbers differ: same game, period, clock and shooter
        unmatched = frame["margin_before"].isna()
        if unmatched.any():
            fallback = margins.rename(columns={
                "gameId": "GAME_ID", "period": "PERIOD", "personId": "PLAYER_ID",
                "margin_before": "margin_fallback",
            }).assign(game_clock_s=lambda m: m["clock_s"].round())
            fallback = fallback.drop_duplicates(["GAME_ID", "PERIOD", "game_clock_s", "PLAYER_ID"])
            frame = frame.merge(
                fallback[["GAME_ID", "PERIOD", "game_clock_s", "PLAYER_ID", "margin_fallback"]],
                on=["GAME_ID", "PERIOD", "game_clock_s", "PLAYER_ID"], how="left",
            )
            frame["margin_before"] = frame["margin_before"].fillna(frame["margin_fallback"])
        frame["score_margin"] = frame["margin_before"]

    game_date = pd.to_datetime(frame["GAME_DATE"].astype(str), format="%Y%m%d", errors="coerce")
    is_three = frame["SHOT_TYPE"].astype(str).str.startswith("3")
    canonical = pd.DataFrame({
        "source": f"NBA Stats shot chart detail, {season} regular season",
        "source_id": frame["GAME_ID"] + "-" + frame["GAME_EVENT_ID"].astype(str),
        "game_id": frame["GAME_ID"],
        "game_date": game_date.dt.date.astype(str),
        "season": season,
        "player_id": frame["PLAYER_ID"],
        "player": frame["PLAYER_NAME"],
        "period": frame["PERIOD"],
        "game_clock_s": frame["game_clock_s"],
        "shot_clock_s": float("nan"),
        "score_margin": frame["score_margin"],
        "zone": frame["SHOT_ZONE_BASIC"],
        "side": frame["SHOT_ZONE_AREA"].map(AREA_TO_SIDE).fillna("unknown"),
        "shot_family": frame["SHOT_ZONE_BASIC"].map(ZONE_TO_FAMILY),
        "shot_value": is_three.map({True: 3, False: 2}),
        "shot_distance_ft": frame["SHOT_DISTANCE"],
        "defender_distance_ft": float("nan"),
        "action_type": frame["ACTION_TYPE"],
        "made": frame["SHOT_MADE_FLAG"].astype(int).astype(bool),
    })
    # a long two from the corner can be labeled "Mid-Range"; trust the zone,
    # but never let a made three be scored as a two
    canonical.loc[is_three.values, "shot_family"] = "3PT"
    canonical = canonical.dropna(subset=["shot_family"])
    return canonical[CANONICAL_COLUMNS]


def _split_rows(frame: pd.DataFrame, scope: str, kind: str, bucket: str) -> list[dict]:
    rows = []
    if scope == "league":
        rows.append({
            "scope": "league", "player_id": 0, "player": "League", "split_kind": kind, "bucket": bucket,
            "fg2m": int(frame["FG2M"].sum()), "fg2a": int(frame["FG2A"].sum()),
            "fg3m": int(frame["FG3M"].sum()), "fg3a": int(frame["FG3A"].sum()),
        })
        return rows
    for _, row in frame.iterrows():
        rows.append({
            "scope": "player", "player_id": int(row["PLAYER_ID"]), "player": row["PLAYER_NAME"],
            "split_kind": kind, "bucket": bucket,
            "fg2m": int(row["FG2M"]), "fg2a": int(row["FG2A"]),
            "fg3m": int(row["FG3M"]), "fg3a": int(row["FG3A"]),
        })
    return rows


def download_tracking_splits(season: str, include_players: bool = True, sleep: float = 0.6) -> pd.DataFrame:
    """FG2/FG3 makes and attempts by closest defender and by shot-clock range."""
    endpoints = _endpoints()
    rows: list[dict] = []
    plans = [("defender", b, {"close_def_dist_range_nullable": r}) for b, r in NBA_DEFENDER_RANGES.items()]
    plans += [("shot_clock", b, {"shot_clock_range_nullable": r}) for b, r in NBA_SHOT_CLOCK_RANGES.items()]
    for kind, bucket, params in plans:
        common = dict(season=season, season_type_all_star="Regular Season", per_mode_simple="Totals", timeout=30)
        teams = endpoints.LeagueDashTeamPtShot(**common, **params).get_data_frames()[0]
        rows += _split_rows(teams, "league", kind, bucket)
        time.sleep(sleep)
        if include_players:
            players = endpoints.LeagueDashPlayerPtShot(**common, **params).get_data_frames()[0]
            rows += _split_rows(players, "player", kind, bucket)
            time.sleep(sleep)
    return pd.DataFrame(rows, columns=SPLIT_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", default="2024-25")
    parser.add_argument("--output-dir", type=Path, default=Path("backend/data"))
    parser.add_argument("--max-games", type=int, default=None,
                        help="Only fetch play-by-play for the first N games (one request each).")
    parser.add_argument("--skip-pbp", action="store_true", help="Skip play-by-play; score margin stays unknown.")
    parser.add_argument("--skip-splits", action="store_true", help="Skip the tracking splits.")
    args = parser.parse_args()

    raw = download_shots(args.season)
    raw.to_csv(args.output_dir / f"nba_shots_raw_{args.season}.csv", index=False)
    margins = None
    if not args.skip_pbp:
        game_ids = sorted(raw["GAME_ID"].astype(str).str.zfill(10).unique())[: args.max_games]
        actions = download_play_by_play(game_ids, args.output_dir / "pbp_cache" / args.season)
        margins = margins_from_play_by_play(actions)
    shots = canonicalize_shots(raw, args.season, margins)
    shots_path = args.output_dir / f"nba_shots_{args.season}.csv"
    shots.to_csv(shots_path, index=False)
    print(f"Saved {len(shots):,} canonical NBA shot attempts to {shots_path}")

    if not args.skip_splits:
        splits = download_tracking_splits(args.season)
        splits_path = args.output_dir / f"nba_tracking_splits_{args.season}.csv"
        splits.to_csv(splits_path, index=False)
        print(f"Saved {len(splits):,} tracking split rows to {splits_path}")


if __name__ == "__main__":
    main()
