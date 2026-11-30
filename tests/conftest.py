from pathlib import Path

import pytest

from rag.chunking import chunk_by_article
from rag.embeddings import HashingEmbedder
from rag.index import VectorIndex
from rag.loader import Page
from rag.search import Searcher

FIXTURES = Path(__file__).parent / "fixtures"


def _pages(file: str, source: str) -> list[Page]:
    """Split each fixture in two pages so page tracking is exercised."""
    lines = (FIXTURES / file).read_text(encoding="utf-8").splitlines()
    half = len(lines) // 2
    return [
        Page(source, file, 1, "\n".join(lines[:half])),
        Page(source, file, 2, "\n".join(lines[half:])),
    ]


@pytest.fixture
def pages() -> list[Page]:
    return _pages("mini_kdv.txt", "KDV") + _pages("mini_kvk.txt", "KVK")


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(n_features=2**12)


@pytest.fixture
def searcher(pages, embedder) -> Searcher:
    index = VectorIndex(embedder)
    index.add(chunk_by_article(pages, max_chars=1500, overlap=100))
    return Searcher(index)
