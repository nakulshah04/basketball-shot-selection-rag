"""Named recommenders the harness can build: name -> factory(train, k).

Every retriever is built from training shots only, so nothing from the
held-out games leaks into retrieval.
"""

from __future__ import annotations

from functools import lru_cache

from backend.evaluation.recommenders import RetrievalVote
from backend.rag.build_corpus import build_documents
from backend.rag.scratch.bm25 import BM25
from backend.rag.scratch.embedders import HashingEmbedder
from backend.rag.scratch.feature_knn import FeatureKNN
from backend.rag.scratch.fusion import HybridRetriever
from backend.rag.scratch.vector_store import VectorStore

_docs_cache: dict[int, list[dict]] = {}


def _documents(train) -> list[dict]:
    key = id(train)
    if key not in _docs_cache:
        _docs_cache[key] = build_documents(train)
    return _docs_cache[key]


def _vote(retriever_factory, name):
    def factory(train, k):
        return RetrievalVote(retriever_factory(_documents(train)), k=k, name=name)
    return factory


def _hybrid(documents):
    return HybridRetriever([FeatureKNN().add(documents), BM25().add(documents)], weights=[2.0, 1.0])


def _ollama_vectors(documents):
    from backend.rag.scratch.embedders import OllamaEmbedder
    return VectorStore(OllamaEmbedder()).add(documents)


def _agent(train, k):
    from backend.agents.recommender import AgentRecommender
    return AgentRecommender(train, k=k)


def _stats_only(kind):
    def factory(train, k):
        from backend.agents.recommender import StatsOnlyRecommender
        return StatsOnlyRecommender(train, k=k, kind=kind, name=f"stats_{kind}")
    return factory


REGISTRY = {
    "stats_knn": _stats_only("knn"),
    "stats_hybrid": _stats_only("hybrid"),
    "bm25_vote": _vote(lambda d: BM25().add(d), "bm25_vote"),
    "hashing_vote": _vote(lambda d: VectorStore(HashingEmbedder()).add(d), "hashing_vote"),
    "ollama_vote": _vote(_ollama_vectors, "ollama_vote"),
    "knn_vote": _vote(lambda d: FeatureKNN().add(d), "knn_vote"),
    "hybrid_vote": _vote(_hybrid, "hybrid_vote"),
    "agent": _agent,
}
