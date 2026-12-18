"""The critic, in code. Checks the model can't talk its way past."""

from __future__ import annotations

from backend.data.schema import SHOT_OPTIONS
from backend.evaluation.metrics import faithfulness, numbers_in


def check_decision(decision: dict, expected_shot: str, evidence_text: str) -> dict:
    """Return {"valid": bool, "reason": str, "faithfulness": float}."""
    problems = []
    shot = decision.get("shot")
    if shot not in (*SHOT_OPTIONS, "INSUFFICIENT EVIDENCE"):
        problems.append(f"shot {shot!r} is not one of {', '.join(SHOT_OPTIONS)}")
    elif shot != expected_shot:
        problems.append(f"the stats table picks {expected_shot}, not {shot}")
    explanation = decision.get("explanation", "")
    score = faithfulness(explanation, evidence_text)
    if score < 1.0:
        invented = sorted(numbers_in(explanation) - numbers_in(evidence_text))
        problems.append(f"numbers not in the evidence: {', '.join(invented)}")
    if expected_shot in SHOT_OPTIONS and expected_shot not in explanation.upper():
        problems.append(f"the explanation never names {expected_shot}")
    if not explanation.strip():
        problems.append("the explanation is empty")
    return {
        "valid": not problems,
        "reason": "; ".join(problems) if problems else "Pick matches the stats table and every number is in the evidence.",
        "faithfulness": score,
    }
