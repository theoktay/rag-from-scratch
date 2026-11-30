"""Glue: documents → chunks → index → search → answer."""

from __future__ import annotations

from .chunking import make_chunks
from .config import Settings, get_settings
from .embeddings import get_embedder
from .generate import Answer, Generator
from .index import VectorIndex
from .loader import load_dir
from .search import Searcher


def ingest(settings: Settings | None = None) -> VectorIndex:
    s = settings or get_settings()
    pages = load_dir(s.data_dir)
    chunks = make_chunks(pages, s.chunking, s.chunk_size, s.chunk_overlap)
    index = VectorIndex(get_embedder(s.embed_backend, s.embed_model))
    index.add(chunks)
    index.save(s.index_dir, meta={"chunking": s.chunking, "chunk_size": s.chunk_size, "overlap": s.chunk_overlap})
    with_article = sum(1 for c in chunks if c.article)
    print(f"✓ {len(pages)} sayfa → {len(chunks)} parça ({with_article} tanesi bir maddeye bağlı) → {s.index_dir}")
    return index


class RAG:
    def __init__(self, searcher: Searcher, generator: Generator, k: int = 5, mode: str = "hybrid"):
        self.searcher = searcher
        self.generator = generator
        self.k = k
        self.mode = mode

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAG:
        s = settings or get_settings()
        if not (s.index_dir / "meta.json").exists():
            raise SystemExit("Index yok. Önce: python -m rag ingest")
        index = VectorIndex.load(s.index_dir, get_embedder(s.embed_backend, s.embed_model))
        return cls(Searcher(index), Generator(s.llm_model, s.max_tokens), k=s.top_k, mode=s.search_mode)

    def retrieve(self, question: str, k: int | None = None, mode: str | None = None):
        return self.searcher.search(question, k or self.k, mode or self.mode)

    def ask(self, question: str, k: int | None = None, mode: str | None = None) -> Answer:
        return self.generator.answer(question, self.retrieve(question, k, mode))
