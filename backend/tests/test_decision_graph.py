import json

from backend.agents import decision_graph, nodes
from backend.data.generate_data import generate
from backend.llm import StubLLM, StubMessage
from backend.rag.build_corpus import build_documents
from backend.reasoning.checks import check_decision
from backend.reasoning.shot_stats import OptionStats, decide, option_table

DOCS = build_documents(generate(n=4000, seed=11))


def _pipeline():
    return decision_graph.build_pipeline(DOCS, kind="knn", k=300)


def test_agent_picks_from_numbers_and_explains_faithfully(monkeypatch):
    monkeypatch.setattr(nodes, "_llm", lambda: StubLLM())
    situation = {"shot_clock": 15, "score_diff": 0, "defender_distance_ft": 8.0, "location": "top of key"}
    result = decision_graph.run_agent("wide open at the top of the key", situation, _pipeline())

    assert result["decision"]["shot"] == "3PT"
    assert result["critique"]["valid"] is True
    assert result["critique"]["faithfulness"] == 1.0
    assert len(result["stats"]) == 3
    assert result["evidence"]


class LyingLLM:
    def invoke(self, messages, **_):
        return StubMessage(json.dumps({"shot": "3PT", "explanation": "3PT hits 99.9% of the time."}))


def test_invented_numbers_are_retried_then_replaced(monkeypatch):
    monkeypatch.setattr(nodes, "_llm", lambda: LyingLLM())
    monkeypatch.setattr(decision_graph.settings, "max_agent_retries", 1)
    situation = {"shot_clock": 15, "score_diff": 0, "defender_distance_ft": 8.0, "location": "top of key"}
    result = decision_graph.run_agent("wide open", situation, _pipeline())

    assert result["retries"] == 1
    assert "99.9" not in result["decision"]["explanation"]
    assert "computed summary" in result["critique"]["reason"]


def test_small_samples_are_shrunk_and_abstain():
    table = option_table([{"shot_family": "3PT", "made": True}] * 3, {"LAYUP": 0.6, "MIDRANGE": 0.4, "3PT": 0.35})
    three = next(row for row in table if row.shot == "3PT")
    assert three.fg < 0.5  # 3 for 3 is not a 100% shot
    assert decide(table).shot == "INSUFFICIENT EVIDENCE"


def test_final_possession_down_three_needs_a_three():
    table = [
        OptionStats("LAYUP", 200, 120, 0.6, 1.2, 1.1, 1.3),
        OptionStats("MIDRANGE", 200, 84, 0.42, 0.84, 0.8, 0.9),
        OptionStats("3PT", 200, 60, 0.30, 0.9, 0.8, 1.0),
    ]
    assert decide(table, {"score_diff": 0}).shot == "LAYUP"
    final = {"score_diff": -3, "period": 4, "game_clock": 6, "shot_clock": 6}
    decision = decide(table, final)
    assert decision.shot == "3PT"
    assert decision.objective.startswith("win probability")


def test_code_critic():
    evidence = "| 3PT | 120 | 41.7% | 1.25 | 1.10-1.40 |"
    good = check_decision({"shot": "3PT", "explanation": "3PT: 1.25 points per shot."}, "3PT", evidence)
    assert good["valid"]
    wrong_pick = check_decision({"shot": "LAYUP", "explanation": "LAYUP is fine."}, "3PT", evidence)
    assert not wrong_pick["valid"]
