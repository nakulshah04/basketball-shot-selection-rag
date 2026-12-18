"""Okapi BM25 from scratch.

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

``k1`` caps how much repeating a term helps; ``b`` controls how much long
documents are penalised.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from backend.rag.base import Hit
from backend.rag.scratch.text import tokenize


class BM25:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[dict] = []
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    def add(self, documents: list[dict]) -> "BM25":
        for document in documents:
            index = len(self.docs)
            self.docs.append(document)
            counts = Counter(tokenize(document["page_content"]))
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((index, count))
        n = len(self.docs)
        self.avgdl = sum(self.lengths) / n if n else 0.0
        self.idf = {
            term: math.log(1 + (n - len(posts) + 0.5) / (len(posts) + 0.5))
            for term, posts in self.postings.items()
        }
        return self

    def scores(self, query: str) -> dict[int, float]:
        totals: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.avgdl)
                totals[index] += idf * tf * (self.k1 + 1) / (tf + norm)
        return totals

    def search(self, query: str, k: int = 5, situation: dict | None = None) -> list[Hit]:
        ranked = sorted(self.scores(query).items(), key=lambda item: -item[1])[:k]
        return [
            Hit(self.docs[i]["id"], self.docs[i]["page_content"], self.docs[i]["metadata"], s, self.name)
            for i, s in ranked
        ]
