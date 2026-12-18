"""A vector store from scratch: brute-force cosine search, then an IVF index.

Brute force compares the query with every vector (exact, O(n)). IVF clusters
the vectors with k-means and only searches the few clusters nearest the
query (approximate, much less work). ``recall_vs_exact`` measures what that
shortcut costs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.rag.base import Hit


def kmeans(vectors: np.ndarray, n_clusters: int, iterations: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means (cosine). Returns (centroids, assignment per vector)."""
    rng = np.random.default_rng(seed)
    centroids = vectors[rng.choice(len(vectors), n_clusters, replace=False)].copy()
    assignment = np.zeros(len(vectors), dtype=int)
    for _ in range(iterations):
        assignment = np.argmax(vectors @ centroids.T, axis=1)
        for cluster in range(n_clusters):
            members = vectors[assignment == cluster]
            if len(members):
                centroid = members.mean(axis=0)
                centroids[cluster] = centroid / (np.linalg.norm(centroid) or 1.0)
    return centroids, assignment


class VectorStore:
    def __init__(self, embedder, name: str | None = None):
        self.embedder = embedder
        self.name = name or f"vector_{embedder.name}"
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.metadata: list[dict] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.centroids: np.ndarray | None = None
        self.lists: list[np.ndarray] = []

    def add(self, documents: list[dict]) -> "VectorStore":
        self.ids += [d["id"] for d in documents]
        self.texts += [d["page_content"] for d in documents]
        self.metadata += [d["metadata"] for d in documents]
        new = self.embedder.embed([d["page_content"] for d in documents])
        self.vectors = new if self.vectors.size == 0 else np.vstack([self.vectors, new])
        self.centroids = None  # index is stale
        return self

    def build_ivf(self, n_lists: int = 64, seed: int = 0) -> "VectorStore":
        n_lists = min(n_lists, len(self.vectors))
        self.centroids, assignment = kmeans(self.vectors, n_lists, seed=seed)
        self.lists = [np.flatnonzero(assignment == c) for c in range(n_lists)]
        return self

    def _hits(self, rows: np.ndarray, scores: np.ndarray) -> list[Hit]:
        return [Hit(self.ids[r], self.texts[r], self.metadata[r], float(s), self.name) for r, s in zip(rows, scores)]

    def search_vector(self, query: np.ndarray, k: int, n_probe: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if n_probe is None or self.centroids is None:
            candidates = np.arange(len(self.vectors))
        else:
            nearest = np.argsort(-(self.centroids @ query))[:n_probe]
            candidates = np.concatenate([self.lists[c] for c in nearest])
        scores = self.vectors[candidates] @ query
        top = np.argsort(-scores)[:k]
        return candidates[top], scores[top]

    def search(self, query: str, k: int = 5, situation: dict | None = None, n_probe: int | None = None) -> list[Hit]:
        vector = self.embedder.embed([query])[0]
        return self._hits(*self.search_vector(vector, k, n_probe))

    def recall_vs_exact(self, queries: list[str], k: int = 10, n_probe: int = 4) -> float:
        """Share of the exact top-k that the IVF search also returns."""
        if self.centroids is None:
            self.build_ivf()
        found = 0
        for vector in self.embedder.embed(queries):
            exact, _ = self.search_vector(vector, k)
            approx, _ = self.search_vector(vector, k, n_probe)
            found += len(set(exact) & set(approx))
        return found / (k * len(queries))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, vectors=self.vectors, ids=np.array(self.ids))

    def load_vectors(self, path: Path, documents: list[dict]) -> "VectorStore":
        """Reuse saved embeddings for the same documents (embedding is the slow part)."""
        saved = np.load(path)
        if list(saved["ids"]) != [d["id"] for d in documents]:
            raise ValueError("Saved vectors were built from different documents.")
        self.ids = [d["id"] for d in documents]
        self.texts = [d["page_content"] for d in documents]
        self.metadata = [d["metadata"] for d in documents]
        self.vectors = saved["vectors"]
        return self
