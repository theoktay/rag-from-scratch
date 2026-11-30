"""A tiny vector index: a normalised matrix + brute-force dot product.

For a few thousand chunks this is exactly what FAISS ``IndexFlatIP`` does, with nothing hidden.
Swap in Chroma / pgvector when the corpus outgrows memory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder


class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and append chunks (new documents don't require a full rebuild)."""
        known = {c.id for c in self.chunks}
        new = [c for c in chunks if c.id not in known]
        if not new:
            return
        vecs = self.embedder.embed_documents([c.text for c in new])
        self.matrix = vecs if self.matrix.size == 0 else np.vstack([self.matrix, vecs])
        self.chunks.extend(new)

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores = self.matrix @ self.embedder.embed_query(query)
        k = min(k, len(self.chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: Path, meta: dict | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.matrix)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in self.chunks)
        info = {"embedder": self.embedder.name, "n_chunks": len(self.chunks), **(meta or {})}
        (directory / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> VectorIndex:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta["embedder"] != embedder.name:
            raise SystemExit(
                f"Index '{meta['embedder']}' ile kurulmuş, şimdiki embedder '{embedder.name}'. "
                "Yeniden kurun: python -m rag ingest"
            )
        index = cls(embedder)
        index.matrix = np.load(directory / "vectors.npy")
        with open(directory / "chunks.jsonl", encoding="utf-8") as f:
            index.chunks = [Chunk(**json.loads(line)) for line in f]
        return index
