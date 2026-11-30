"""Measure, don't guess.

* ``check_testset``   — sanity check: does each expected article exist and contain the evidence phrase?
* ``retrieval_grid``  — hit@k and MRR for {article, fixed} chunking × {vector, bm25, hybrid} search.
                        Needs no LLM, so every change can be re-measured for free.
* ``answer_eval``     — runs the full RAG on the test set: citation rate, correct-article citation,
                        refusal on out-of-scope questions, token usage. Writes answers.jsonl for Ragas.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from .chunking import Chunk, chunk_by_article, make_chunks
from .embeddings import Embedder
from .index import VectorIndex
from .loader import Page
from .search import MODES, Searcher
from .text import normalize


def load_testset(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def in_scope(items: list[dict]) -> list[dict]:
    return [it for it in items if it.get("article")]


def is_relevant(chunk: Chunk, item: dict) -> bool:
    """The chunk is from the expected article AND contains the evidence phrase.

    Requiring the phrase keeps the comparison fair: a fixed-size window that merely overlaps the right
    article (and two neighbours) does not get credit unless it holds the text that answers the question.
    """
    if chunk.source != item["source"] or item["article"] not in chunk.articles:
        return False
    return not item.get("keyword") or normalize(item["keyword"]) in normalize(chunk.text)


# ---------------------------------------------------------------- test set sanity check
def check_testset(pages: list[Page], items: list[dict]) -> list[str]:
    """Return a list of problems (empty = every expected article exists and contains its phrase)."""
    articles: dict[tuple[str, str], str] = {}
    for c in chunk_by_article(pages, max_chars=100_000, overlap=0):
        if c.article:
            key = (c.source, c.article)
            articles[key] = articles.get(key, "") + "\n" + c.text
    problems = []
    for it in in_scope(items):
        key = (it["source"], it["article"])
        if key not in articles:
            problems.append(f"{it['id']}: {it['source']} md. {it['article']} metinde bulunamadı")
        elif it.get("keyword") and normalize(it["keyword"]) not in normalize(articles[key]):
            problems.append(f"{it['id']}: '{it['keyword']}' ifadesi {it['source']} md. {it['article']} içinde yok")
    return problems


# ---------------------------------------------------------------- retrieval
def retrieval_metrics(searcher: Searcher, items: list[dict], k: int, mode: str) -> dict:
    hits, rr, latencies = [], [], []
    for it in in_scope(items):
        t0 = time.perf_counter()
        results = searcher.search(it["question"], k=k, mode=mode)
        latencies.append(time.perf_counter() - t0)
        rank = next((i for i, (c, _) in enumerate(results, start=1) if is_relevant(c, it)), None)
        hits.append(rank is not None)
        rr.append(1.0 / rank if rank else 0.0)
    n = len(hits)
    return {
        "mode": mode,
        "k": k,
        "n": n,
        "hit_rate": sum(hits) / n if n else 0.0,
        "mrr": sum(rr) / n if n else 0.0,
        "p50_ms": 1000 * statistics.median(latencies) if latencies else 0.0,
    }


def retrieval_grid(
    pages: list[Page],
    embedder: Embedder,
    items: list[dict],
    k: int = 5,
    configs: list[tuple[str, int, int]] | None = None,
) -> list[dict]:
    configs = configs or [("article", 1500, 150), ("article", 800, 80), ("fixed", 1000, 100), ("fixed", 500, 50)]
    rows = []
    for strategy, size, overlap in configs:
        index = VectorIndex(embedder)
        index.add(make_chunks(pages, strategy, size, overlap))
        searcher = Searcher(index)
        for mode in MODES:
            row = retrieval_metrics(searcher, items, k, mode)
            row.update({"chunking": f"{strategy}-{size}/{overlap}", "n_chunks": len(index), "embedder": embedder.name})
            rows.append(row)
    return rows


def retrieval_table(rows: list[dict]) -> str:
    lines = [
        "| Chunking | Parça | Arama | hit@k | MRR | p50 (ms) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['chunking']} | {r['n_chunks']} | {r['mode']} | {r['hit_rate']:.2f} | {r['mrr']:.2f} | {r['p50_ms']:.1f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- end-to-end answers
def answer_eval(rag, items: list[dict], out_path: Path) -> dict:
    """Run the full pipeline. Requires ANTHROPIC_API_KEY."""
    rows = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            t0 = time.perf_counter()
            ans = rag.ask(it["question"])
            row = {**ans.to_dict(), "id": it["id"], "reference": it.get("reference"),
                   "expected": f"{it['source']} md. {it['article']}" if it.get("article") else None,
                   "latency_s": time.perf_counter() - t0}
            row["cited_expected"] = bool(it.get("article")) and any(is_relevant(c, it) for c in ans.citations)
            row["retrieved_expected"] = bool(it.get("article")) and any(is_relevant(c, it) for c, _ in ans.hits)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)

    scoped = [r for r in rows if r["expected"]]
    oos = [r for r in rows if not r["expected"]]
    pct = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {
        "n": len(rows),
        "answered_with_citation": pct([bool(r["sources"]) and not r["refused"] for r in scoped]),
        "cited_expected_article": pct([r["cited_expected"] for r in scoped]),
        "false_refusal": pct([r["refused"] for r in scoped]),
        "refused_when_retrieval_missed": pct([r["refused"] for r in scoped if not r["retrieved_expected"]]),
        "out_of_scope_refusal": pct([r["refused"] for r in oos]),
        "avg_input_tokens": statistics.mean(r["input_tokens"] for r in rows) if rows else 0,
        "avg_output_tokens": statistics.mean(r["output_tokens"] for r in rows) if rows else 0,
        "p95_latency_s": sorted(r["latency_s"] for r in rows)[int(0.95 * (len(rows) - 1))] if rows else 0,
    }


def answer_table(m: dict) -> str:
    labels = {
        "answered_with_citation": "Kaynaklı cevap oranı (kapsam içi)",
        "cited_expected_article": "Doğru maddeyi kaynak gösterme",
        "false_refusal": "Gereksiz 'bilmiyorum' (kapsam içi)",
        "refused_when_retrieval_missed": "Retrieval kaçırınca 'bilmiyorum' deme",
        "out_of_scope_refusal": "Kapsam dışı soruda 'bilmiyorum'",
        "avg_input_tokens": "Ort. girdi token",
        "avg_output_tokens": "Ort. çıktı token",
        "p95_latency_s": "p95 süre (sn)",
    }
    lines = ["| Metrik | Değer |", "|---|---:|"]
    for key, label in labels.items():
        v = m[key]
        lines.append(f"| {label} | {v:.2f} |" if isinstance(v, float) else f"| {label} | {v} |")
    return "\n".join(lines)
