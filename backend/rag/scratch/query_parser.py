"""Turn free text into a structured situation (self-querying).

"Tatum on the left wing, down 2, 8 on the clock, defender 3 feet away"
-> {"location": "left wing", "score_diff": -2, "shot_clock": 8.0,
    "defender_distance_ft": 3.0, ...}

The regex parser handles the common phrasings with no model. ``parse_with_llm``
asks the chat model for the same JSON and falls back to the regex result.
"""

from __future__ import annotations

import json
import re

from backend.data.schema import LOCATION_ALIASES, METERS_TO_FEET

NUM = r"(\d+(?:\.\d+)?)"
PATTERNS = {
    "defender": re.compile(rf"defender\D{{0,25}}?{NUM}\s*(ft|feet|foot|m|meters?|metres?)\b|{NUM}\s*(ft|feet|foot|m|meters?)\s+(?:away|of space|cushion)", re.I),
    "shot_clock": re.compile(rf"{NUM}\s*(?:s|sec|secs|seconds)?\s*(?:on|left on)?\s*(?:the\s+)?(?:shot\s*)?clock|shot clock\D{{0,10}}{NUM}", re.I),
    "down": re.compile(rf"\b(?:down|trail(?:ing)?)\s+(?:by\s+)?{NUM}", re.I),
    "up": re.compile(rf"\b(?:up|lead(?:ing)?)\s+(?:by\s+)?{NUM}", re.I),
    "tied": re.compile(r"\btied?\b|\btie game\b", re.I),
    "period": re.compile(r"\b(?:Q|quarter\s*|period\s*)([1-4])\b|\b([1-4])(?:st|nd|rd|th)\s+quarter\b|\b(overtime|OT)\b", re.I),
}
EXPIRING = re.compile(r"shot clock (?:expiring|winding down|running out)|end of (?:the )?clock", re.I)


def parse_situation(text: str) -> dict:
    situation: dict = {}
    lowered = text.lower()
    for alias in sorted(LOCATION_ALIASES, key=len, reverse=True):
        if alias in lowered:
            situation["location"] = alias
            break
    if match := PATTERNS["defender"].search(text):
        value, unit = (match.group(1), match.group(2)) if match.group(1) else (match.group(3), match.group(4))
        feet = float(value) * (METERS_TO_FEET if unit.lower().startswith("m") else 1.0)
        situation["defender_distance_ft"] = round(feet, 1)
    elif re.search(r"\b(wide open|no defender|uncontested)\b", text, re.I):
        situation["defender_distance_ft"] = 8.0
    elif re.search(r"\b(tight|contested|smothered)\b", text, re.I):
        situation["defender_distance_ft"] = 1.5
    if match := PATTERNS["shot_clock"].search(text):
        situation["shot_clock"] = min(float(match.group(1) or match.group(2)), 24.0)
    elif EXPIRING.search(text):
        situation["shot_clock"] = 2.0
    elif re.search(r"\bearly (?:in the )?(?:shot )?clock\b|fast break|transition", text, re.I):
        situation["shot_clock"] = 20.0
    if match := PATTERNS["down"].search(text):
        situation["score_diff"] = -int(float(match.group(1)))
    elif match := PATTERNS["up"].search(text):
        situation["score_diff"] = int(float(match.group(1)))
    elif PATTERNS["tied"].search(text):
        situation["score_diff"] = 0
    if match := PATTERNS["period"].search(text):
        situation["period"] = 5 if match.group(3) else int(match.group(1) or match.group(2))
    return situation


def parse_with_llm(text: str, llm=None) -> dict:
    from langchain_core.messages import HumanMessage

    from backend.llm import get_llm
    from backend.utils.json_utils import safe_json_parse

    fallback = parse_situation(text)
    prompt = (
        "Extract the basketball situation as JSON with any of these keys: location, "
        "defender_distance_ft (feet), shot_clock (seconds, 0-24), score_diff (offense minus defense), "
        "period, player. Leave out keys the text doesn't give.\n\nText: " + text
    )
    try:
        parsed = safe_json_parse((llm or get_llm()).invoke([HumanMessage(content=prompt)]).content)
    except Exception:
        return fallback
    allowed = {"location", "defender_distance_ft", "shot_clock", "score_diff", "period", "player"}
    merged = {**fallback, **{k: v for k, v in parsed.items() if k in allowed and v is not None}}
    return json.loads(json.dumps(merged))
