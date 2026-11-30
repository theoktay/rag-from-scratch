"""Central configuration. Everything can be overridden with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Public, copyright-free sources (Turkish statutes are not protected by copyright, FSEK md. 31).
SOURCES = [
    {
        "label": "KDV",
        "name": "3065 sayılı Katma Değer Vergisi Kanunu",
        "url": "https://www.mevzuat.gov.tr/MevzuatMetin/1.5.3065.pdf",
        "page_url": "https://www.mevzuat.gov.tr/mevzuat?MevzuatNo=3065&MevzuatTur=1&MevzuatTertip=5",
        "file": "3065_kdv.pdf",
    },
    {
        "label": "KVK",
        "name": "5520 sayılı Kurumlar Vergisi Kanunu",
        "url": "https://www.mevzuat.gov.tr/MevzuatMetin/1.5.5520.pdf",
        "page_url": "https://www.mevzuat.gov.tr/mevzuat?MevzuatNo=5520&MevzuatTur=1&MevzuatTertip=5",
        "file": "5520_kvk.pdf",
    },
]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("RAG_DATA_DIR", str(ROOT / "data" / "raw"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("RAG_INDEX_DIR", str(ROOT / "index"))))
    results_dir: Path = field(default_factory=lambda: Path(_env("RAG_RESULTS_DIR", str(ROOT / "results"))))
    testset_path: Path = field(default_factory=lambda: Path(_env("RAG_TESTSET", str(ROOT / "data" / "testset.jsonl"))))

    # Embeddings: "st" = sentence-transformers (multilingual, good for Turkish),
    # "hashing" = dependency-light char n-gram fallback (used in tests / offline).
    embed_backend: str = field(default_factory=lambda: _env("EMBED_BACKEND", "st"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "intfloat/multilingual-e5-small"))

    # Chunking: "article" (split at "Madde N –") or "fixed" (every N characters).
    chunking: str = field(default_factory=lambda: _env("CHUNKING", "article"))
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "1500")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))

    # Retrieval
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    search_mode: str = field(default_factory=lambda: _env("SEARCH_MODE", "hybrid"))

    # Generation
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "claude-haiku-5-5"))
    max_tokens: int = field(default_factory=lambda: int(_env("MAX_TOKENS", "800")))


def get_settings() -> Settings:
    return Settings()
