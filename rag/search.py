"""Keyword (BM25), vector and hybrid search. Hybrid = Reciprocal Rank Fusion of the two."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .index import VectorIndex
from .text import tokenize

MODES = ("vector", "bm25", "hybrid")


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank). Rank-based, so no score scaling needed."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


class Searcher:
    def __init__(self, index: VectorIndex):
        self.index = index
        self.bm25 = BM25Index(index.chunks)
        self._by_id = {c.id: c for c in index.chunks}

    def search(self, query: str, k: int = 5, mode: str = "hybrid", candidates: int = 30) -> list[tuple[Chunk, float]]:
        if mode == "vector":
            return self.index.search(query, k)
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode != "hybrid":
            raise ValueError(f"mode {MODES} içinden olmalı, geldi: {mode}")
        vec = [c.id for c, _ in self.index.search(query, candidates)]
        kw = [c.id for c, _ in self.bm25.search(query, candidates)]
        fused = rrf([vec, kw])
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(self._by_id[i], fused[i]) for i in top]
