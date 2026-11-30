"""CLI:  python -m rag <command>

  download         mevzuat.gov.tr'den KDV ve KVK metinlerini indir
  ingest           chunk → embed → index
  ask "soru"       kaynaklı cevap
  check            test setindeki madde/ifade eşleşmelerini doğrula
  eval-retrieval   chunking × arama modu tablosu (LLM gerekmez)
  eval-answers     uçtan uca cevap metrikleri (ANTHROPIC_API_KEY gerekir)
  eval-ragas       Ragas skorları (requirements-eval.txt + API key)
  serve            FastAPI (http://localhost:8000/docs)
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--force", action="store_true")
    sub.add_parser("ingest")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("-k", type=int)
    a.add_argument("--mode", choices=["vector", "bm25", "hybrid"])
    sub.add_parser("check")
    r = sub.add_parser("eval-retrieval")
    r.add_argument("-k", type=int, default=5)
    sub.add_parser("eval-answers")
    g = sub.add_parser("eval-ragas")
    g.add_argument("--judge", default="claude-sonnet-5-5")
    sv = sub.add_parser("serve")
    sv.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    s = get_settings()

    if args.cmd == "download":
        from .loader import download_sources

        download_sources(s.data_dir, force=args.force)

    elif args.cmd == "ingest":
        from .pipeline import ingest

        ingest(s)

    elif args.cmd == "ask":
        from .pipeline import RAG

        ans = RAG.from_settings(s).ask(args.question, k=args.k, mode=args.mode)
        print(ans.text)
        if ans.sources():
            print("\nKaynaklar:")
            for i, src in enumerate(ans.sources(), start=1):
                print(f"  {i}. {src}")

    elif args.cmd == "check":
        from .evaluate import check_testset, load_testset
        from .loader import load_dir

        problems = check_testset(load_dir(s.data_dir), load_testset(s.testset_path))
        if problems:
            print("\n".join(problems))
            print(f"\n✗ {len(problems)} sorun. Test setini düzeltin (data/testset.jsonl).")
            return 1
        print("✓ Test setindeki her madde metinde var ve kanıt ifadesini içeriyor.")

    elif args.cmd == "eval-retrieval":
        from .embeddings import get_embedder
        from .evaluate import load_testset, retrieval_grid, retrieval_table
        from .loader import load_dir

        rows = retrieval_grid(load_dir(s.data_dir), get_embedder(s.embed_backend, s.embed_model), load_testset(s.testset_path), k=args.k)
        table = retrieval_table(rows)
        s.results_dir.mkdir(parents=True, exist_ok=True)
        (s.results_dir / "retrieval.md").write_text(table + "\n", encoding="utf-8")
        (s.results_dir / "retrieval.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(table)

    elif args.cmd == "eval-answers":
        from .evaluate import answer_eval, answer_table, load_testset
        from .pipeline import RAG

        metrics = answer_eval(RAG.from_settings(s), load_testset(s.testset_path), s.results_dir / "answers.jsonl")
        table = answer_table(metrics)
        (s.results_dir / "answers.md").write_text(f"Model: {s.llm_model}, arama: {s.search_mode}, k={s.top_k}\n\n{table}\n", encoding="utf-8")
        print(table)

    elif args.cmd == "eval-ragas":
        from .embeddings import get_embedder
        from .ragas_eval import ragas_table, run_ragas

        scores = run_ragas(s.results_dir / "answers.jsonl", get_embedder(s.embed_backend, s.embed_model), args.judge)
        table = ragas_table(scores)
        (s.results_dir / "ragas.md").write_text(f"Hakem model: {args.judge}\n\n{table}\n", encoding="utf-8")
        print(table)

    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("rag.api:app", host="0.0.0.0", port=args.port)

    return 0


if __name__ == "__main__":
    sys.exit(main())
