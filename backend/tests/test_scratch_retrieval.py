import numpy as np

from backend.data.generate_data import generate
from backend.rag.base import Hit
from backend.rag.build_corpus import build_documents
from backend.rag.scratch.bm25 import BM25
from backend.rag.scratch.embedders import HashingEmbedder
from backend.rag.scratch.feature_knn import FeatureKNN
from backend.rag.scratch.fusion import reciprocal_rank_fusion
from backend.rag.scratch.query_parser import parse_situation
from backend.rag.scratch.vector_store import VectorStore, kmeans

DOCS = [
    {"id": "a", "page_content": "Restricted Area layup made", "metadata": {}},
    {"id": "b", "page_content": "Above the Break 3 jump shot missed", "metadata": {}},
    {"id": "c", "page_content": "Left Corner 3 jump shot made", "metadata": {}},
]


def test_bm25_prefers_rare_matching_terms():
    hits = BM25().add(DOCS).search("corner jump shot", k=3)
    assert hits[0].id == "c"
    assert BM25().add(DOCS).search("nothing matches", k=3) == []


def test_vector_store_exact_search_finds_itself():
    store = VectorStore(HashingEmbedder(dim=256)).add(DOCS)
    assert store.search("Left Corner 3 jump shot made", k=1)[0].id == "c"


def test_ivf_recall_is_high_with_enough_probes():
    documents = build_documents(generate(n=600, seed=4))
    store = VectorStore(HashingEmbedder(dim=256)).add(documents).build_ivf(n_lists=8)
    queries = [d["page_content"] for d in documents[:20]]
    # probing every list is exact search; only tie order can differ
    assert store.recall_vs_exact(queries, k=5, n_probe=8) >= 0.95
    assert 0 < store.recall_vs_exact(queries, k=5, n_probe=1) <= 1.0


def test_kmeans_separates_two_directions():
    points = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=float)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    _, assignment = kmeans(points, 2, seed=1)
    assert assignment[0] == assignment[1] != assignment[2] == assignment[3]


def test_feature_knn_returns_numerically_close_situations():
    documents = build_documents(generate(n=2000, seed=4))
    hits = FeatureKNN().add(documents).search(k=20, situation={"defender_distance_ft": 1.0, "shot_clock": 3.0})
    defenders = [h.metadata["defender_distance_ft"] for h in hits]
    clocks = [h.metadata["shot_clock_s"] for h in hits]
    assert max(defenders) < 3.0
    assert max(clocks) < 8.0


def test_rrf_rewards_agreement():
    a, b, c = (Hit(i, i) for i in "abc")
    fused = reciprocal_rank_fusion([[a, b, c], [b, c, a]])
    assert fused[0].id == "b"


def test_query_parser():
    situation = parse_situation("Down 2, 8 seconds on the shot clock, defender 1 meter away on the left wing, 4th quarter")
    assert situation == {
        "location": "left wing", "defender_distance_ft": 3.3, "shot_clock": 8.0,
        "score_diff": -2, "period": 4,
    }
    assert parse_situation("Shot clock expiring, wide open at top of key")["shot_clock"] == 2.0
    assert parse_situation("tie game, tight defense")["defender_distance_ft"] == 1.5
