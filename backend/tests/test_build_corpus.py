import pandas as pd

from backend.data.generate_data import generate
from backend.data.ingest_nba_shots import canonicalize_shots
from backend.rag.build_corpus import build_documents


RAW_SHOT = {
    "GAME_ID": "0022400001", "GAME_EVENT_ID": 7, "PLAYER_ID": 1, "PLAYER_NAME": "A Player",
    "PERIOD": 4, "MINUTES_REMAINING": 1, "SECONDS_REMAINING": 5, "ACTION_TYPE": "Jump Shot",
    "SHOT_TYPE": "3PT Field Goal", "SHOT_ZONE_BASIC": "Above the Break 3",
    "SHOT_ZONE_AREA": "Left Side Center(LC)", "SHOT_DISTANCE": 26, "SHOT_MADE_FLAG": 1,
    "GAME_DATE": "20250101",
}


def test_nba_shot_document_keeps_source_and_leaves_unknowns_out():
    shots = canonicalize_shots(pd.DataFrame([RAW_SHOT]), "2024-25")
    document = build_documents(shots)[0]

    assert document["id"] == "0022400001-7"
    assert document["metadata"]["made"] is True
    assert document["metadata"]["shot_family"] == "3PT"
    # shot distance must never be reported as defender distance
    assert document["metadata"]["defender_distance_ft"] == "unknown"
    assert "closest defender" not in document["page_content"]
    assert "26 ft from the rim" in document["page_content"]
    assert "NBA Stats shot chart" in document["page_content"]


def test_synthetic_documents_include_defender_and_clock():
    document = build_documents(generate(n=3, seed=1))[0]
    assert "closest defender" in document["page_content"]
    assert "shot clock" in document["page_content"]
    assert document["metadata"]["defender_bucket"] != "unknown"


def test_stat_cards_are_documents():
    splits = pd.DataFrame([{
        "scope": "league", "player_id": 0, "player": "League", "split_kind": "defender",
        "bucket": "0-2 ft", "fg2m": 50, "fg2a": 100, "fg3m": 30, "fg3a": 100,
    }])
    documents = build_documents(generate(n=1, seed=1), splits, "2024-25")
    card = documents[-1]
    assert card["metadata"]["doc_type"] == "stat_card"
    assert "twos 50/100 (50.0%)" in card["page_content"]
