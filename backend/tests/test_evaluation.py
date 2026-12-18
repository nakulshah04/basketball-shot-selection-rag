from backend.data.generate_data import generate
from backend.evaluation.dataset import build_cases, split_by_date
from backend.evaluation.metrics import faithfulness, ndcg_at_k, recall_at_k, summarize
from backend.evaluation.recommenders import LeagueBest
from backend.evaluation.run_eval import evaluate
from backend.llm import StubLLM


def test_split_keeps_games_apart():
    train, test = split_by_date(generate(n=2000, seed=2))
    assert train["game_date"].max() < test["game_date"].min()
    assert not set(train["game_id"]) & set(test["game_id"])


def test_cases_have_labels_and_comparables():
    train, test = split_by_date(generate(n=8000, seed=2))
    cases = build_cases(train, test, min_attempts=10)
    assert cases
    case = cases[0]
    assert case.best_shot == max(case.points_per_shot, key=case.points_per_shot.get)
    assert case.comparable_ids


def test_retrieval_metrics():
    assert recall_at_k(["a", "b", "c", "d"], {"a", "c"}, 4) == 0.5
    assert ndcg_at_k(["a", "x"], {"a"}, 10) == 1.0
    assert ndcg_at_k(["x", "a"], {"a"}, 10) < 1.0


def test_faithfulness_flags_invented_numbers():
    evidence = "| 3PT | 120 | 41.7% | 1.25 |"
    assert faithfulness("3PT at 1.25 points on 41.7%", evidence) == 1.0
    assert faithfulness("3PT at 1.40 points", evidence) == 0.0
    assert faithfulness("no numbers here", evidence) == 1.0


def test_harness_scores_a_baseline():
    train, test = split_by_date(generate(n=8000, seed=2))
    cases = build_cases(train, test, min_attempts=10)
    summary = summarize(evaluate(LeagueBest(train), cases, k=10))
    assert summary["cases"] == len(cases)
    assert 0 <= summary["agreement"] <= 1


def test_stub_llm_picks_the_best_row():
    table = "| LAYUP | 80 | 55.0% | 1.10 |\n| 3PT | 90 | 40.0% | 1.20 |"
    reply = StubLLM().invoke([type("M", (), {"content": table})()])
    assert '"shot": "3PT"' in reply.content
