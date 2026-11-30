import json
from pathlib import Path

from rag.evaluate import check_testset, load_testset, retrieval_grid, retrieval_metrics

ROOT = Path(__file__).resolve().parent.parent


def test_check_testset_flags_missing_article_and_phrase(pages):
    items = [
        {"id": "ok", "source": "KDV", "article": "30", "keyword": "binek otomobil", "question": "q"},
        {"id": "no-article", "source": "KDV", "article": "99", "keyword": "x", "question": "q"},
        {"id": "no-phrase", "source": "KVK", "article": "12", "keyword": "yüzde yüz", "question": "q"},
        {"id": "oos", "source": None, "article": None, "keyword": None, "question": "q"},
    ]
    problems = check_testset(pages, items)
    assert len(problems) == 2
    assert problems[0].startswith("no-article") and problems[1].startswith("no-phrase")


def test_retrieval_metrics(searcher):
    items = [
        {"id": "a", "source": "KDV", "article": "30", "question": "binek otomobil KDV indirimi"},
        {"id": "b", "source": "KVK", "article": "13", "question": "emsallere uygunluk ilkesi ilişkili kişi"},
        {"id": "oos", "source": None, "article": None, "question": "asgari ücret"},
    ]
    m = retrieval_metrics(searcher, items, k=3, mode="hybrid")
    assert m["n"] == 2  # out-of-scope questions are not scored for retrieval
    assert m["hit_rate"] == 1.0 and m["mrr"] == 1.0


def test_retrieval_grid_covers_every_combination(pages, embedder):
    items = [{"id": "a", "source": "KDV", "article": "30", "question": "binek otomobil"}]
    rows = retrieval_grid(pages, embedder, items, k=3, configs=[("article", 1500, 100), ("fixed", 300, 30)])
    assert len(rows) == 6  # configs given explicitly
    assert {r["chunking"] for r in rows} == {"article-1500/100", "fixed-300/30"}


def test_shipped_testset_is_well_formed():
    items = load_testset(ROOT / "data" / "testset.jsonl")
    assert 30 <= len(items) <= 60
    assert len({it["id"] for it in items}) == len(items)
    for it in items:
        assert it["question"].strip() and it["difficulty"] in {"basit", "zor"}
        if it["article"]:
            assert it["source"] in {"KDV", "KVK"} and it["keyword"] and it["reference"]
    assert any(it["article"] is None for it in items), "need out-of-scope questions to test refusals"
    json.dumps(items, ensure_ascii=False)
