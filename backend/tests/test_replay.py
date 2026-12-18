import asyncio

from fastapi.testclient import TestClient

from backend import app as app_module
from backend.agents import decision_graph, nodes
from backend.api import realtime
from backend.data.generate_data import generate
from backend.data.schema import location_words, resolve_location
from backend.llm import StubLLM
from backend.rag.build_corpus import build_documents
from backend.realtime.replay import game_events, pick_game
from backend.reasoning.shot_stats import player_aware_table

SHOTS = generate(n=4000, seed=12)


def test_location_words_round_trip():
    for zone, side in [("Left Corner 3", "left"), ("Mid-Range", "right"), ("Above the Break 3", "center"),
                       ("Restricted Area", "center"), ("Mid-Range", "center")]:
        assert resolve_location(location_words(zone, side)) == (side, zone)


def test_replay_events_carry_situation_and_outcome():
    game_id = pick_game(SHOTS)
    events = game_events(SHOTS, game_id)
    assert events
    first = events[0]
    assert first["situation"]["exclude_game_id"] == game_id
    assert first["actual"]["shot"] in ("LAYUP", "MIDRANGE", "3PT")
    periods = [e["situation"]["period"] for e in events]
    assert periods == sorted(periods)


def test_replay_never_retrieves_the_same_game():
    pipeline = decision_graph.build_pipeline(build_documents(SHOTS), kind="knn", k=300)
    game_id = pick_game(SHOTS)
    situation = game_events(SHOTS, game_id)[0]["situation"]
    hits = pipeline.retriever.search("", k=300, situation=situation)
    assert all(hit.metadata["game_id"] != game_id for hit in hits)


def test_player_table_uses_the_shooter_when_there_is_enough_data():
    metas = [d["metadata"] for d in build_documents(SHOTS)]
    priors = {"LAYUP": 0.6, "MIDRANGE": 0.42, "3PT": 0.36}
    _, basis = player_aware_table(metas, priors, {"player": "Synthetic Shooter"})
    assert basis.startswith("Synthetic Shooter's")
    _, basis = player_aware_table(metas[:5], priors, {"player": "Synthetic Shooter"})
    assert "only" in basis


def test_replay_websocket_sends_preview_then_decision(monkeypatch, tmp_path):
    path = tmp_path / "shots.csv"
    SHOTS.to_csv(path, index=False)
    pipeline = decision_graph.build_pipeline(build_documents(SHOTS), kind="knn", k=300)
    monkeypatch.setattr(decision_graph, "default_pipeline", lambda: pipeline)
    monkeypatch.setattr(nodes, "_llm", lambda: StubLLM())
    monkeypatch.setattr(realtime.settings, "shot_data_csv", path)
    monkeypatch.setattr(realtime.settings, "event_delay_seconds", 0)

    with TestClient(app_module.app).websocket_connect("/ws/realtime?mode=replay") as ws:
        assert ws.receive_json()["mode"] == "replay"
        preview = ws.receive_json()
        assert "preview" in preview and preview["actual"]["shot"]
        assert "exclude_game_id" not in preview["event"]
        full = ws.receive_json()
        assert full["decision"]["shot"] in ("LAYUP", "MIDRANGE", "3PT", "INSUFFICIENT EVIDENCE")
        assert len(full["stats"]) == 3
