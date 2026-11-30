"""Answer generation with numbered citations, and an explicit "I don't know"."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunking import Chunk

NO_ANSWER = "Bu soruya verilen kaynaklarda cevap bulamadım."

SYSTEM_PROMPT = f"""Sen Türk vergi mevzuatı (KDV Kanunu ve Kurumlar Vergisi Kanunu) üzerine çalışan bir asistansın.
Kurallar:
1. YALNIZCA aşağıda numaralandırılmış kaynak parçalarını kullan. Kendi bilgini ekleme.
2. Her cümlenin sonunda dayandığın kaynağı köşeli parantezle göster: [1], [2] gibi.
3. Kaynaklar soruyu cevaplamıyorsa, başka hiçbir şey yazmadan tam olarak şunu yaz: {NO_ANSWER}
4. Kısa, açık ve Türkçe cevap ver. Madde numarası kaynaklarda geçiyorsa belirt."""


@dataclass
class Answer:
    question: str
    text: str
    hits: list[tuple[Chunk, float]]
    citations: list[Chunk] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def refused(self) -> bool:
        return NO_ANSWER in self.text

    @property
    def grounded(self) -> bool:
        """Answered with at least one valid citation, or explicitly refused."""
        return self.refused or bool(self.citations)

    def sources(self) -> list[str]:
        return [c.citation() for c in self.citations]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "sources": self.sources(),
            "contexts": [c.text for c, _ in self.hits],
            "retrieved": [c.citation() for c, _ in self.hits],
            "refused": self.refused,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def build_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(f"[{i}] ({chunk.citation()})\n{chunk.text}" for i, (chunk, _) in enumerate(hits, start=1))


def build_user_message(question: str, hits: list[tuple[Chunk, float]]) -> str:
    return f"KAYNAKLAR:\n\n{build_context(hits)}\n\nSORU: {question}"


def extract_citations(text: str, hits: list[tuple[Chunk, float]]) -> list[Chunk]:
    """Map [n] markers back to chunks; ignore numbers that point nowhere (a hallucinated cite)."""
    seen, out = set(), []
    for n in (int(x) for x in re.findall(r"\[(\d+)\]", text)):
        if 1 <= n <= len(hits) and n not in seen:
            seen.add(n)
            out.append(hits[n - 1][0])
    return out


class Generator:
    def __init__(self, model: str, max_tokens: int = 800, client=None):
        self.model = model
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        return self._client

    def answer(self, question: str, hits: list[tuple[Chunk, float]]) -> Answer:
        if not hits:
            return Answer(question, NO_ANSWER, hits, model=self.model)
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_message(question, hits)}],
        )
        text = "".join(block.text for block in msg.content if block.type == "text").strip()
        return Answer(
            question=question,
            text=text,
            hits=hits,
            citations=extract_citations(text, hits),
            model=self.model,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
        )
