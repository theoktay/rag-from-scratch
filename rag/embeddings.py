"""Embedders. Both return L2-normalised float32 matrices so cosine similarity == dot product."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .text import normalize


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Multilingual sentence-transformers model (default: intfloat/multilingual-e5-small).

    E5 models expect "query: " / "passage: " prefixes — forgetting them costs recall.
    """

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self._e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" if self._e5 else t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([f"query: {text}" if self._e5 else text])[0]


class HashingEmbedder:
    """Character n-gram hashing vectors. No model download, deterministic, weak semantics.

    Good enough for tests and as a lexical baseline; not a substitute for a real model.
    """

    def __init__(self, n_features: int = 2**14):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = f"hashing-char-3-5-{n_features}"
        self.vectorizer = HashingVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), n_features=n_features,
            alternate_sign=False, norm="l2", preprocessor=normalize,
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def get_embedder(backend: str, model_name: str) -> Embedder:
    if backend == "st":
        return SentenceTransformerEmbedder(model_name)
    if backend == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Bilinmeyen embedding backend: {backend}")
