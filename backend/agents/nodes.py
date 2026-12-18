"""Graph nodes. Retrieval and the decision are code; the model only explains."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage

from backend.llm import get_llm
from backend.reasoning.checks import check_decision
from backend.reasoning.shot_stats import decide, player_aware_table, table_markdown, template_explanation
from backend.utils.json_utils import normalize_critique, safe_json_parse
from backend.utils.prompts import CRITIC_PROMPT, DECISION_SCHEMA, EXPLAIN_PROMPT


@lru_cache
def _llm():
    return get_llm(json_schema=DECISION_SCHEMA)


@lru_cache
def _critic_llm():
    return get_llm()


def make_retrieve_node(retriever, k: int):
    def retrieve_node(state):
        hits = retriever.search(state["query"], k=k, situation=state.get("situation"))
        state["hits"] = hits
        state["context"] = "\n".join(hit.text for hit in hits[:8])
        return state
    return retrieve_node


def make_stats_node(priors, adjuster=None):
    def stats_node(state):
        table, basis = player_aware_table([hit.metadata for hit in state["hits"]], priors, state.get("situation"), adjuster)
        state["shot_decision"] = decide(table, state.get("situation"))
        state["shot_decision"].basis = basis
        state["table"] = table_markdown(table)
        state["evidence_text"] = state["table"] + "\n" + state["context"]
        return state
    return stats_node


def explain_node(state):
    shot_decision = state["shot_decision"]
    if shot_decision.shot == "INSUFFICIENT EVIDENCE":
        state["decision"] = {"shot": shot_decision.shot, "explanation": shot_decision.reason, "confidence": 0.0}
        return state
    feedback = state.get("feedback", "")
    prompt = EXPLAIN_PROMPT.format(
        query=state["query"], table=state["table"] + f"\n(Based on {state['shot_decision'].basis}.)", objective=shot_decision.objective,
        shot=shot_decision.shot, context=state["context"],
        feedback=f"- Your last answer was rejected: {feedback}" if feedback else "",
    )
    messages = [SystemMessage(content="You explain decisions using only the numbers you are given."),
                HumanMessage(content=prompt)]
    parsed = safe_json_parse(_llm().invoke(messages).content)
    state["decision"] = {
        "shot": str(parsed.get("shot", "")).upper(),
        "explanation": str(parsed.get("explanation", "")).strip(),
        "confidence": shot_decision.confidence,
    }
    return state


def check_node(state):
    state["critique"] = check_decision(state["decision"], state["shot_decision"].shot, state["evidence_text"])
    return state


def fallback_node(state):
    """Out of retries: keep the code's pick and use the code-written explanation."""
    shot_decision = state["shot_decision"]
    state["decision"] = {
        "shot": shot_decision.shot,
        "explanation": template_explanation(shot_decision),
        "confidence": shot_decision.confidence,
    }
    state["critique"] = {
        "valid": True,
        "reason": f"Model explanation failed the checks ({state['critique']['reason']}); used the computed summary.",
        "faithfulness": 1.0,
    }
    return state


def llm_critic_node(state):
    """Optional second opinion on clarity, from a model, after the code checks pass."""
    messages = [
        SystemMessage(content="You are a strict validation agent."),
        HumanMessage(content=CRITIC_PROMPT.format(decision=state["decision"], context=state["evidence_text"])),
    ]
    review = normalize_critique(_critic_llm().invoke(messages).content)
    if not review["valid"]:
        state["critique"]["reason"] += f" Model critic note: {review['reason']}"
    return state
