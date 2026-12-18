"""The interface every retriever implements, library-backed or hand-built."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0
    retriever: str = ""


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5, situation: dict | None = None) -> list[Hit]: ...
