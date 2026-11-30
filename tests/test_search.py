import pytest

from rag.chunking import chunk_by_article
from rag.index import VectorIndex
from rag.search import rrf


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused["a"] == pytest.approx(fused["b"])
    assert fused["a"] > fused["c"] > 0
    assert max(fused, key=fused.get) in {"a", "b"}


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_binek_otomobil_finds_kdv_30(searcher, mode):
    results = searcher.search("Binek otomobil alışındaki KDV indirilebilir mi?", k=3, mode=mode)
    assert results[0][0].source == "KDV" and results[0][0].article == "30"


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
def test_ortulu_sermaye_finds_kvk_12(searcher, mode):
    top = searcher.search("öz sermayenin üç katını aşan borç örtülü sermaye", k=3, mode=mode)[0][0]
    assert (top.source, top.article) == ("KVK", "12")


def test_unknown_mode_rejected(searcher):
    with pytest.raises(ValueError):
        searcher.search("x", mode="magic")


def test_index_roundtrip_and_incremental_add(tmp_path, pages, embedder):
    chunks = chunk_by_article(pages)
    index = VectorIndex(embedder)
    index.add(chunks[:3])
    index.add(chunks)  # already-known ids are skipped
    assert len(index) == len(chunks)
    index.save(tmp_path, meta={"chunking": "article"})
    loaded = VectorIndex.load(tmp_path, embedder)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert loaded.search("örtülü sermaye", 1)[0][0].id == index.search("örtülü sermaye", 1)[0][0].id


def test_index_refuses_other_embedder(tmp_path, pages, embedder):
    from rag.embeddings import HashingEmbedder

    index = VectorIndex(embedder)
    index.add(chunk_by_article(pages))
    index.save(tmp_path)
    with pytest.raises(SystemExit):
        VectorIndex.load(tmp_path, HashingEmbedder(n_features=2**10))
