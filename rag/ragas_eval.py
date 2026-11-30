"""Ragas scores (faithfulness, answer relevancy, context precision/recall) on answers.jsonl.

Install extras first:  pip install -r requirements-eval.txt
Claude is the judge LLM; our own embedder is reused for answer relevancy.
"""

from __future__ import annotations

import json
from pathlib import Path

from .embeddings import Embedder


def _langchain_embeddings(embedder: Embedder):
    from langchain_core.embeddings import Embeddings

    class _Adapter(Embeddings):
        def embed_documents(self, texts):
            return embedder.embed_documents(list(texts)).tolist()

        def embed_query(self, text):
            return embedder.embed_query(text).tolist()

    return _Adapter()


def build_dataset(answers_path: Path):
    from ragas import EvaluationDataset

    with open(answers_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    samples = [
        {
            "user_input": r["question"],
            "retrieved_contexts": r["contexts"],
            "response": r["answer"],
            "reference": r["reference"],
        }
        for r in rows
        if r.get("reference")  # out-of-scope questions have no reference answer
    ]
    return EvaluationDataset.from_list(samples)


def run_ragas(answers_path: Path, embedder: Embedder, judge_model: str) -> dict[str, float]:
    from langchain_anthropic import ChatAnthropic
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    llm = LangchainLLMWrapper(ChatAnthropic(model=judge_model, max_tokens=2048))
    emb = LangchainEmbeddingsWrapper(_langchain_embeddings(embedder))
    result = evaluate(
        dataset=build_dataset(answers_path),
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=llm,
        embeddings=emb,
    )
    df = result.to_pandas()
    skip = {"user_input", "retrieved_contexts", "response", "reference"}
    return {col: float(df[col].mean()) for col in df.columns if col not in skip}


def ragas_table(scores: dict[str, float]) -> str:
    lines = ["| Ragas metriği | Skor |", "|---|---:|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in scores.items()]
    return "\n".join(lines)
