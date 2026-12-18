"""Chat model factory: local Ollama, or a deterministic stub for tests and CI."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from backend.config import get_settings


@dataclass
class StubMessage:
    content: str


class StubLLM:
    """Answers decision prompts from the stats table in the prompt, without a model.

    It picks the row with the highest points per shot and quotes its numbers,
    and approves every critique. That keeps the whole pipeline runnable offline
    and makes evaluation runs reproducible.
    """

    ROW = re.compile(r"^\|\s*(LAYUP|MIDRANGE|3PT)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)\s*\|", re.M)

    def invoke(self, messages, **_):
        prompt = "\n".join(getattr(m, "content", str(m)) for m in messages)
        if "valid (true/false)" in prompt or '"valid"' in prompt:
            return StubMessage(json.dumps({"valid": True, "reason": "Stub critic approves."}))
        rows = self.ROW.findall(prompt)
        if not rows:
            return StubMessage(json.dumps({"shot": "INSUFFICIENT EVIDENCE", "explanation": "No stats table.", "confidence": 0}))
        shot, attempts, fg, pps = max(rows, key=lambda r: float(r[3]))
        explanation = f"{shot} averages {pps} points per shot on {fg}% from {attempts} comparable attempts."
        return StubMessage(json.dumps({"shot": shot, "explanation": explanation, "confidence": 0.5}))


def get_llm(mode: str | None = None, json_schema: dict | None = None):
    settings = get_settings()
    mode = mode or settings.llm_mode
    if mode == "stub":
        return StubLLM()
    from langchain_ollama import ChatOllama

    kwargs = {"model": settings.llm_model, "temperature": settings.llm_temperature}
    if json_schema is not None:
        kwargs["format"] = json_schema  # Ollama structured outputs
    return ChatOllama(**kwargs)
