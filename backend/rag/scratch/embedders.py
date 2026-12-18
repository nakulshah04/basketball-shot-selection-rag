"""Embedding functions: text -> unit vector.

``HashingEmbedder`` needs no model: it hashes word unigrams and bigrams into a
fixed number of buckets. It is a stand-in for offline tests and a useful
contrast: it captures shared words but knows nothing about meaning.
"""

from __future__ import annotations

import hashlib

import numpy as np

from backend.rag.scratch.text import tokenize


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            for token in tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]:
                index, sign = self._bucket(token)
                matrix[row, index] += sign
        return normalize_rows(matrix)


class OllamaEmbedder:
    """Real dense embeddings from the local Ollama model (same one Chroma uses)."""

    name = "ollama"

    def __init__(self, model: str | None = None, batch_size: int = 64):
        from langchain_ollama import OllamaEmbeddings

        from backend.config import get_settings

        self.client = OllamaEmbeddings(model=model or get_settings().embedding_model)
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            vectors += self.client.embed_documents(texts[start:start + self.batch_size])
        return normalize_rows(np.asarray(vectors, dtype=np.float32))
