"""Turn retrieved shots into numbers the decision can stand on.

Retrieved attempts are aggregated per option into attempts, makes, FG% and
points per shot. Small samples are shrunk toward a prior (the league rate for
that option), so 3 makes out of 4 doesn't read as a 75% shot. Confidence comes
from how clearly the best option beats the runner-up given those sample
sizes, not from the model's opinion of itself.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd

from backend.data.schema import SHOT_OPTIONS, SHOT_POINTS, defender_bucket, shot_clock_bucket

PRIOR_STRENGTH = 25  # the prior counts as this many attempts
MIN_TOTAL_ATTEMPTS = 30
MIN_OPTION_ATTEMPTS = 8


@dataclass
class OptionStats:
    shot: str
    attempts: int
    makes: int
    fg: float  # shrunk make rate
    points_per_shot: float
    low: float  # 90% range of points per shot
    high: float
    adjusted_by: str = ""


@dataclass
class ShotDecision:
    shot: str
    confidence: float
    objective: str
    reason: str
    table: list[OptionStats]
    basis: str = "comparable attempts across the league"

    def table_dicts(self) -> list[dict]:
        return [asdict(row) for row in self.table]


def league_priors(rows: pd.DataFrame | list[dict]) -> dict[str, float]:
    frame = pd.DataFrame(rows)
    rates = frame.groupby("shot_family")["made"].mean()
    return {option: float(rates.get(option, 0.45)) for option in SHOT_OPTIONS}


class TrackingAdjuster:
    """Use league tracking splits when shot rows lack defender distance or shot clock.

    factor = (FG for that shot value in the situation's bucket) / (FG for that
    shot value overall). Defender and shot-clock factors are multiplied, which
    assumes the two effects are independent.
    """

    def __init__(self, splits: pd.DataFrame):
        league = splits[splits["scope"] == "league"]
        self.rates: dict[tuple[str, str, int], float] = {}
        self.overall: dict[tuple[str, int], float] = {}
        for kind, group in league.groupby("split_kind"):
            for value, made, att in ((2, "fg2m", "fg2a"), (3, "fg3m", "fg3a")):
                total_att = group[att].sum()
                if total_att:
                    self.overall[(kind, value)] = group[made].sum() / total_att
                for _, row in group.iterrows():
                    if row[att]:
                        self.rates[(kind, row["bucket"], value)] = row[made] / row[att]

    def factor(self, shot: str, situation: dict) -> tuple[float, str]:
        value = SHOT_POINTS[shot]
        factor, notes = 1.0, []
        for kind, bucket in (
            ("defender", defender_bucket(situation.get("defender_distance_ft"))),
            ("shot_clock", shot_clock_bucket(situation.get("shot_clock"))),
        ):
            rate = self.rates.get((kind, bucket, value))
            overall = self.overall.get((kind, value))
            if rate and overall:
                factor *= rate / overall
                notes.append(f"{kind.replace('_', ' ')} {bucket}")
        return factor, ", ".join(notes)


def option_table(
    hits_metadata: list[dict],
    priors: dict[str, float],
    situation: dict | None = None,
    adjuster: TrackingAdjuster | None = None,
) -> list[OptionStats]:
    situation = situation or {}
    table = []
    for option in SHOT_OPTIONS:
        rows = [m for m in hits_metadata if m.get("shot_family") == option]
        attempts = len(rows)
        makes = sum(1 for m in rows if m.get("made") in (True, "True", 1))
        prior = priors.get(option, 0.45)
        adjusted_by = ""
        # if most retrieved rows don't know the defender, borrow the signal from tracking splits
        unknown_defender = sum(1 for m in rows if m.get("defender_distance_ft") in (None, "unknown"))
        if adjuster and attempts and unknown_defender / attempts > 0.5:
            factor, adjusted_by = adjuster.factor(option, situation)
        else:
            factor = 1.0
        fg = (makes + PRIOR_STRENGTH * prior) / (attempts + PRIOR_STRENGTH)
        fg = min(0.99, fg * factor)
        sd = math.sqrt(fg * (1 - fg) / (attempts + PRIOR_STRENGTH))
        value = SHOT_POINTS[option]
        table.append(OptionStats(
            shot=option, attempts=attempts, makes=makes, fg=round(fg, 3),
            points_per_shot=round(value * fg, 2),
            low=round(value * max(0.0, fg - 1.645 * sd), 2),
            high=round(value * min(1.0, fg + 1.645 * sd), 2),
            adjusted_by=adjusted_by,
        ))
    return table


MIN_PLAYER_ATTEMPTS = 20


def player_aware_table(
    hits_metadata: list[dict],
    priors: dict[str, float],
    situation: dict | None = None,
    adjuster: TrackingAdjuster | None = None,
) -> tuple[list[OptionStats], str]:
    """League table first; if the shooter has enough comparable attempts, shrink theirs toward it.

    Two levels of shrinkage: league rate -> comparable situations -> this player.
    """
    situation = situation or {}
    general = option_table(hits_metadata, priors, situation, adjuster)
    player = situation.get("player")
    if not player:
        return general, "comparable attempts across the league"
    own = [m for m in hits_metadata if m.get("player") == player]
    if len(own) < MIN_PLAYER_ATTEMPTS:
        return general, f"comparable league attempts (only {len(own)} by {player})"
    situational_priors = {row.shot: row.fg for row in general}
    return option_table(own, situational_priors, situation), f"{player}'s comparable attempts, shrunk toward the league"


def _phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def final_possession(situation: dict) -> bool:
    period, clock = situation.get("period"), situation.get("game_clock")
    return bool(period and clock is not None and period >= 4 and clock <= situation.get("shot_clock", 24))


def decide(table: list[OptionStats], situation: dict | None = None) -> ShotDecision:
    situation = situation or {}
    total = sum(row.attempts for row in table)
    usable = [row for row in table if row.attempts >= MIN_OPTION_ATTEMPTS]
    if total < MIN_TOTAL_ATTEMPTS or len(usable) < 2:
        return ShotDecision("INSUFFICIENT EVIDENCE", 0.0, "none",
                            f"Only {total} comparable attempts were found.", table)

    margin = situation.get("score_diff", 0)
    objective = "points per shot"
    # value of a make on the last possession: a tie is worth about half a win (overtime)
    if final_possession(situation) and -3 <= margin <= 0:
        objective = "win probability on the final possession"

        def win_value(row: OptionStats) -> float:
            points = SHOT_POINTS[row.shot]
            if points + margin > 0:
                return row.fg
            if points + margin == 0:
                return 0.5 * row.fg
            return 0.0

        ranked = sorted(usable, key=win_value, reverse=True)
        best, second = ranked[0], ranked[1]
        gap = win_value(best) - win_value(second)
        sd = math.sqrt(best.fg * (1 - best.fg) / (best.attempts + PRIOR_STRENGTH)
                       + second.fg * (1 - second.fg) / (second.attempts + PRIOR_STRENGTH))
    else:
        ranked = sorted(usable, key=lambda row: row.points_per_shot, reverse=True)
        best, second = ranked[0], ranked[1]
        gap = best.points_per_shot - second.points_per_shot
        sd = math.sqrt(
            (SHOT_POINTS[best.shot] ** 2) * best.fg * (1 - best.fg) / (best.attempts + PRIOR_STRENGTH)
            + (SHOT_POINTS[second.shot] ** 2) * second.fg * (1 - second.fg) / (second.attempts + PRIOR_STRENGTH)
        )
    confidence = round(_phi(gap / sd) if sd else 1.0, 2)
    reason = (f"{best.shot} leads on {objective}: {best.points_per_shot} vs {second.points_per_shot} "
              f"points per shot for {second.shot}.")
    return ShotDecision(best.shot, confidence, objective, reason, table)


def table_markdown(table: list[OptionStats]) -> str:
    lines = ["| shot | attempts | FG% | pts/shot | 90% range |", "| --- | --- | --- | --- | --- |"]
    for row in table:
        lines.append(f"| {row.shot} | {row.attempts} | {row.fg * 100:.1f}% | {row.points_per_shot:.2f} | "
                     f"{row.low:.2f}-{row.high:.2f} |")
    return "\n".join(lines)


def template_explanation(decision: ShotDecision) -> str:
    """Code-written explanation, used when the model's explanation fails the checks."""
    if decision.shot == "INSUFFICIENT EVIDENCE":
        return decision.reason
    best = next(row for row in decision.table if row.shot == decision.shot)
    others = "; ".join(f"{row.shot} {row.points_per_shot:.2f}" for row in decision.table if row.shot != decision.shot)
    return (f"{best.shot} is the pick on {decision.objective}: {best.fg * 100:.1f}% on {best.attempts} comparable "
            f"attempts, {best.points_per_shot:.2f} points per shot (others: {others}).")
