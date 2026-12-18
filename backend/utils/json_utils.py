import json
import re
from typing import Any


def safe_json_parse(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}

    candidates = [value.strip()]
    fenced_match = re.search(r"```(?:json)?\s*(.*?)```", value, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        candidates.append(fenced_match.group(1).strip())

    object_match = re.search(r"\{.*\}", value, re.DOTALL)
    if object_match:
        candidates.append(object_match.group(0))

    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    return {}


ALLOWED_SHOTS = ("LAYUP", "MIDRANGE", "3PT")
SHOT_SYNONYMS = {
    "3": "3PT", "THREE": "3PT", "3PT FIELD GOAL": "3PT", "3-POINTER": "3PT", "THREE POINTER": "3PT",
    "MID-RANGE": "MIDRANGE", "MID RANGE": "MIDRANGE", "JUMPER": "MIDRANGE",
    "DUNK": "LAYUP", "RIM": "LAYUP", "DRIVE": "LAYUP", "PAINT": "LAYUP",
}


def normalize_shot(value: Any) -> str:
    """Map a model's shot label onto the allowed labels, or INSUFFICIENT EVIDENCE."""
    shot = str(value or "").strip().upper()
    shot = SHOT_SYNONYMS.get(shot, shot)
    return shot if shot in ALLOWED_SHOTS else "INSUFFICIENT EVIDENCE"


def normalize_decision(value: Any) -> dict[str, Any]:
    parsed = safe_json_parse(value)
    shot = normalize_shot(parsed.get("shot"))
    confidence = parsed.get("confidence", 0.0)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        "shot": shot,
        "explanation": str(parsed.get("explanation", "")).strip(),
        "confidence": confidence,
    }


def normalize_critique(value: Any) -> dict[str, Any]:
    parsed = safe_json_parse(value)
    valid = parsed.get("valid", False)
    if isinstance(valid, str):
        valid = valid.strip().lower() == "true"

    return {
        "valid": bool(valid),
        "reason": str(parsed.get("reason", "")).strip(),
    }
