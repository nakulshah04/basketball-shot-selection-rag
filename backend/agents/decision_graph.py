"""retrieve -> stats -> explain -> check, with bounded retries.

The shot is picked in code from aggregated evidence. The model writes the
explanation; the code checks it and retries with feedback, and after
``max_agent_retries`` falls back to a code-written explanation. An optional
model critic can add a note on clarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from langgraph.graph import END, StateGraph

from backend.agents import nodes
from backend.config import get_settings
from backend.reasoning.shot_stats import TrackingAdjuster, league_priors
from backend.rag.scratch.query_parser import parse_situation

settings = get_settings()


@dataclass
class Pipeline:
    retriever: object
    priors: dict
    adjuster: TrackingAdjuster | None
    k: int
    graph: object


def build_graph(retriever, priors, adjuster=None, k: int | None = None, use_llm_critic: bool | None = None):
    k = k or settings.retriever_k
    use_llm_critic = settings.use_llm_critic if use_llm_critic is None else use_llm_critic
    graph = StateGraph(dict)
    graph.add_node("retrieve", nodes.make_retrieve_node(retriever, k))
    graph.add_node("stats", nodes.make_stats_node(priors, adjuster))
    graph.add_node("explain", nodes.explain_node)
    graph.add_node("check", nodes.check_node)
    graph.add_node("prepare_retry", prepare_retry_node)
    graph.add_node("fallback", nodes.fallback_node)
    graph.add_node("llm_critic", nodes.llm_critic_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "stats")
    graph.add_edge("stats", "explain")
    graph.add_edge("explain", "check")

    def route(state):
        if state["critique"]["valid"]:
            return "llm_critic" if use_llm_critic else END
        if state.get("retries", 0) < settings.max_agent_retries:
            return "prepare_retry"
        return "fallback"

    graph.add_conditional_edges("check", route, {
        "prepare_retry": "prepare_retry", "fallback": "fallback", "llm_critic": "llm_critic", END: END,
    })
    graph.add_edge("prepare_retry", "explain")
    graph.add_edge("fallback", END)
    graph.add_edge("llm_critic", END)
    return graph.compile()


def prepare_retry_node(state):
    state["retries"] = state.get("retries", 0) + 1
    state["feedback"] = state["critique"]["reason"]
    return state


def build_retriever(documents: list[dict], kind: str | None = None):
    kind = kind or settings.retriever
    if kind == "chroma":
        from backend.rag.retriever import ChromaRetriever
        return ChromaRetriever()
    from backend.rag.scratch.bm25 import BM25
    from backend.rag.scratch.feature_knn import FeatureKNN
    from backend.rag.scratch.fusion import HybridRetriever

    knn = FeatureKNN(player_weight=settings.player_weight).add(documents)
    if kind == "knn":
        return knn
    return HybridRetriever([knn, BM25().add(documents)], weights=[2.0, 1.0], fetch=max(200, settings.retriever_k))


def build_pipeline(documents: list[dict], splits: pd.DataFrame | None = None, kind: str | None = None,
                   k: int | None = None) -> Pipeline:
    shots = [d["metadata"] for d in documents if d["metadata"].get("doc_type", "shot") == "shot"]
    priors = league_priors(shots)
    adjuster = TrackingAdjuster(splits) if splits is not None and not splits.empty else None
    retriever = build_retriever(documents, kind)
    k = k or settings.retriever_k
    return Pipeline(retriever, priors, adjuster, k, build_graph(retriever, priors, adjuster, k))


@lru_cache
def default_pipeline() -> Pipeline:
    from backend.rag.build_corpus import load_corpus

    documents = load_corpus(settings.shot_corpus_jsonl)
    splits_path = settings.tracking_splits_csv
    splits = pd.read_csv(splits_path) if splits_path and Path(splits_path).exists() else None
    return build_pipeline(documents, splits)


def run_agent(query: str, situation: dict | None = None, pipeline: Pipeline | None = None) -> dict:
    pipeline = pipeline or default_pipeline()
    situation = situation or parse_situation(query)
    result = pipeline.graph.invoke({"query": query, "situation": situation, "retries": 0})
    shot_decision = result["shot_decision"]
    result["stats"] = shot_decision.table_dicts()
    result["objective"] = shot_decision.objective
    result["basis"] = shot_decision.basis
    result["evidence"] = [
        {
            "source": str(hit.metadata.get("source", "unknown")),
            "source_id": str(hit.metadata.get("source_id", hit.id)),
            "player": str(hit.metadata.get("player", "unknown")),
            "location": str(hit.metadata.get("zone", "unknown")),
            "shot_type": str(hit.metadata.get("shot_family", "unknown")),
            "made": hit.metadata.get("made") in (True, "True", 1),
            "text": hit.text,
            "score": round(float(hit.score), 4),
            "retriever": hit.retriever,
        }
        for hit in result["hits"][:10]
    ]
    return result


def quick_decision(situation: dict, pipeline: Pipeline | None = None) -> dict:
    """Numbers only, no model: what the dashboard shows while the explanation is written."""
    from backend.api.schemas import GameSituation
    from backend.reasoning.shot_stats import decide, player_aware_table

    pipeline = pipeline or default_pipeline()
    query = GameSituation(**situation).to_query()
    hits = pipeline.retriever.search(query, k=pipeline.k, situation=situation)
    table, basis = player_aware_table([h.metadata for h in hits], pipeline.priors, situation, pipeline.adjuster)
    decision = decide(table, situation)
    return {
        "shot": decision.shot, "confidence": decision.confidence, "objective": decision.objective,
        "basis": basis, "stats": decision.table_dicts(),
    }
