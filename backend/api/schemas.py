from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.data.schema import (
    METERS_TO_FEET,
    defender_bucket,
    is_clutch,
    margin_bucket,
    resolve_location,
    shot_clock_bucket,
)


class GameSituation(BaseModel):
    """One live decision point. Feet and seconds; shot clock and game clock are separate."""

    shot_clock: float = Field(ge=0, le=24, description="Seconds left on the shot clock.")
    score_diff: int = Field(ge=-100, le=100, description="Offense score minus defense score.")
    defender_distance_ft: float = Field(ge=0, le=47, description="Closest defender, in feet.")
    location: str = Field(min_length=1, max_length=80)
    game_clock: float | None = Field(default=None, ge=0, le=720, description="Seconds left in the period.")
    period: int | None = Field(default=None, ge=1, le=10)
    player: str | None = Field(default=None, max_length=80)
    exclude_game_id: str | None = Field(default=None, description="Replay only: leave this game out of retrieval.")

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_fields(cls, data: Any) -> Any:
        """Older clients sent ``time_remaining`` (shot clock) and ``defender_distance`` in meters."""
        if isinstance(data, dict):
            data = dict(data)
            if "shot_clock" not in data and "time_remaining" in data:
                data["shot_clock"] = min(float(data.pop("time_remaining")), 24.0)
            if "defender_distance_ft" not in data and "defender_distance" in data:
                data["defender_distance_ft"] = round(float(data.pop("defender_distance")) * METERS_TO_FEET, 1)
        return data

    @property
    def side(self) -> str:
        return resolve_location(self.location)[0]

    @property
    def zone(self) -> str:
        return resolve_location(self.location)[1]

    def buckets(self) -> dict[str, Any]:
        return {
            "defender_bucket": defender_bucket(self.defender_distance_ft),
            "shot_clock_bucket": shot_clock_bucket(self.shot_clock),
            "margin_bucket": margin_bucket(self.score_diff),
            "clutch": is_clutch(self.period, self.game_clock, self.score_diff),
            "side": self.side,
        }

    def to_query(self) -> str:
        who = f"{self.player} has the ball" if self.player else "Ball handler"
        clock = ""
        if self.game_clock is not None and self.period is not None:
            clock = f", period {self.period} with {int(self.game_clock) // 60}:{int(self.game_clock) % 60:02d} left"
        return (
            f"{who} at the {self.location} ({self.zone}, {self.side} side), "
            f"closest defender {self.defender_distance_ft:.1f} ft, "
            f"{self.shot_clock:.0f} s on the shot clock, score margin {self.score_diff:+d}{clock}"
        )


class Evidence(BaseModel):
    source: str
    source_id: str
    player: str
    location: str
    shot_type: str
    made: bool
    text: str
    score: float | None = None
    retriever: str | None = None


class Decision(BaseModel):
    shot: Literal["LAYUP", "MIDRANGE", "3PT", "INSUFFICIENT EVIDENCE"]
    explanation: str
    confidence: float = Field(ge=0, le=1)


class Critique(BaseModel):
    valid: bool
    reason: str


class DecisionResponse(BaseModel):
    situation: GameSituation
    decision: Decision
    critique: Critique
    evidence: list[Evidence]
    stats: list[dict[str, Any]] = []
