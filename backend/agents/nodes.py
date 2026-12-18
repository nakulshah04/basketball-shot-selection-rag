from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage

from backend.llm import get_llm
from backend.utils.json_utils import normalize_critique, normalize_decision


@lru_cache
def _llm():
    return get_llm()

def decision_node(state):
    messages = [
        SystemMessage(content="You are a decision-making agent."),
        HumanMessage(
            content=state["decision_prompt"].format(
                context=state["context"],
                query=state["query"]
            )
        )
    ]
    response = _llm().invoke(messages)
    state["decision"] = normalize_decision(response.content)
    return state

def critic_node(state):
    messages = [
        SystemMessage(content="You are a strict validation agent."),
        HumanMessage(
            content=state["critic_prompt"].format(
                decision=state["decision"],
                context=state["context"]
            )
        )
    ]
    response = _llm().invoke(messages)
    state["critique"] = normalize_critique(response.content)
    return state
