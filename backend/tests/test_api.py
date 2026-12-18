from fastapi.testclient import TestClient

from backend import app as app_module


def test_decision_endpoint_returns_structured_evidence(monkeypatch):
    monkeypatch.setattr(app_module, "run_agent", lambda query, situation=None: {
        "decision": {"shot": "3PT", "explanation": "Open look.", "confidence": 0.8},
        "critique": {"valid": True, "reason": "Grounded."},
        "stats": [],
        "evidence": [{
            "source": "NBA Stats", "source_id": "1", "player": "A Player",
            "location": "Left Corner 3", "shot_type": "3PT Field Goal",
            "made": True, "text": "Recorded shot.",
        }],
    })
    response = TestClient(app_module.app).post("/api/decisions", json={
        "shot_clock": 8, "score_diff": -2,
        "defender_distance_ft": 6.0, "location": "left wing",
    })
    assert response.status_code == 200
    assert response.json()["evidence"][0]["source_id"] == "1"


def test_legacy_situation_fields_are_converted():
    from backend.api.schemas import GameSituation

    situation = GameSituation(time_remaining=30, score_diff=1, defender_distance=1.0, location="left wing")
    assert situation.shot_clock == 24
    assert situation.defender_distance_ft == 3.3
    assert situation.side == "left"
    assert situation.buckets()["defender_bucket"] == "2-4 ft"
