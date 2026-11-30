"""HTTP API.  uvicorn rag.api:app  →  http://localhost:8000/docs"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .pipeline import RAG

app = FastAPI(title="rag-from-scratch", description="Türk vergi mevzuatı üzerinde kaynaklı soru-cevap")


@lru_cache(maxsize=1)
def get_rag() -> RAG:
    return RAG.from_settings()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["Binek otomobil alışında ödenen KDV indirilebilir mi?"])
    k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["vector", "bm25", "hybrid"] | None = None


class Source(BaseModel):
    citation: str
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    ans = get_rag().ask(req.question, k=req.k, mode=req.mode)
    return AskResponse(
        answer=ans.text,
        refused=ans.refused,
        sources=[Source(citation=c.citation(), text=c.text) for c in ans.citations],
    )
