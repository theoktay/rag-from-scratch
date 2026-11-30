"""Chunking strategies.

* ``chunk_by_article`` — statute-aware: one chunk per "Madde N –", long articles are
  windowed with overlap. Every chunk knows its law, article and page.
* ``chunk_fixed`` — the naive baseline: every N characters, structure ignored.

Both record *which articles a chunk overlaps* so retrieval can be scored the same way.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import asdict, dataclass, field
from itertools import groupby

from .loader import Page

# "Madde 1 –", "MADDE 32/A-", "Geçici Madde 2 –", "Ek Madde 1 –".
# mevzuat.gov.tr texts sometimes break the line between "Madde" and the number ("Madde\n1 –") and use
# non-breaking spaces, so whitespace after the keyword may include a newline.
ARTICLE_RE = re.compile(
    r"(?m)^[^\S\n]*(?P<prefix>(?:GEÇİCİ|Geçici|EK|Ek)\s+)?(?:MADDE|Madde)\s+"
    r"(?P<num>\d+)(?:\s*/\s*(?P<letter>[A-ZÇĞİÖŞÜ]))?\s*[-–—]"
)


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    file: str
    page: int
    articles: list[str] = field(default_factory=list)

    @property
    def article(self) -> str | None:
        return self.articles[0] if self.articles else None

    def citation(self) -> str:
        art = f" md. {self.article}" if self.article else ""
        return f"{self.source}{art}, s. {self.page}"

    def to_dict(self) -> dict:
        return asdict(self)


def article_label(match: re.Match) -> str:
    prefix = (match.group("prefix") or "").strip()
    label = match.group("num")
    if match.group("letter"):
        label += "/" + match.group("letter").upper()
    if prefix:
        label = ("Geçici " if prefix.lower().startswith("g") else "Ek ") + label
    return label


def _join_pages(pages: list[Page]) -> tuple[str, list[int], list[int]]:
    """Concatenate pages; return text plus (start offsets, page numbers) for lookup."""
    parts, starts, numbers, pos = [], [], [], 0
    for p in pages:
        starts.append(pos)
        numbers.append(p.page)
        parts.append(p.text + "\n")
        pos += len(p.text) + 1
    return "".join(parts), starts, numbers


def _page_at(offset: int, starts: list[int], numbers: list[int]) -> int:
    return numbers[max(0, bisect.bisect_right(starts, offset) - 1)]


def _heading_start(text: str, match_start: int) -> int:
    """Statutes put a short title on the line before "Madde N –" (e.g. "Vergi sorumlusu:").
    Pull that title into the article it belongs to."""
    prev_end = text.rfind("\n", 0, match_start)
    if prev_end <= 0:
        return match_start
    prev_start = text.rfind("\n", 0, prev_end) + 1
    line = text[prev_start:prev_end].strip()
    if line and len(line) <= 100 and not line.endswith((".", ";", ",")):
        return prev_start
    return match_start


def window(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    """Split text into ~size-char windows that end on whitespace, with overlap."""
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(" ", start + size // 2, end))
            end = cut if cut > start else end
        piece = text[start:end].strip()
        if piece:
            out.append((start, piece))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


def _article_spans(text: str) -> list[tuple[int, int, str]]:
    matches = list(ARTICLE_RE.finditer(text))
    spans = []
    for i, m in enumerate(matches):
        start = _heading_start(text, m.start())
        end = _heading_start(text, matches[i + 1].start()) if i + 1 < len(matches) else len(text)
        spans.append((start, end, article_label(m)))
    return spans


def _articles_overlapping(spans: list[tuple[int, int, str]], start: int, end: int) -> list[str]:
    return [label for s, e, label in spans if s < end and e > start]


def _by_document(pages: list[Page]):
    for (source, file), group in groupby(pages, key=lambda p: (p.source, p.file)):
        yield source, file, list(group)


def chunk_by_article(pages: list[Page], max_chars: int = 1500, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, file, doc_pages in _by_document(pages):
        text, starts, numbers = _join_pages(doc_pages)
        spans = _article_spans(text)
        if not spans:  # not a statute: fall back to paragraph windows
            spans = [(0, len(text), None)]
        elif spans[0][0] > 0:
            spans.insert(0, (0, spans[0][0], None))  # preamble / title page
        for start, end, label in spans:
            body = text[start:end]
            for j, (off, piece) in enumerate(window(body, max_chars, overlap)):
                if len(piece) < 40 and label is None:
                    continue
                chunks.append(
                    Chunk(
                        id=f"{source}-{label or 'giris'}-{start}-{j}",
                        text=piece,
                        source=source,
                        file=file,
                        page=_page_at(start + off, starts, numbers),
                        articles=[label] if label else [],
                    )
                )
    return chunks


def chunk_fixed(pages: list[Page], size: int = 1000, overlap: int = 100) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, file, doc_pages in _by_document(pages):
        text, starts, numbers = _join_pages(doc_pages)
        spans = _article_spans(text)
        for j, (off, piece) in enumerate(window(text, size, overlap)):
            chunks.append(
                Chunk(
                    id=f"{source}-fixed-{j}",
                    text=piece,
                    source=source,
                    file=file,
                    page=_page_at(off, starts, numbers),
                    articles=_articles_overlapping(spans, off, off + len(piece)),
                )
            )
    return chunks


def make_chunks(pages: list[Page], strategy: str, size: int, overlap: int) -> list[Chunk]:
    if strategy == "article":
        return chunk_by_article(pages, size, overlap)
    if strategy == "fixed":
        return chunk_fixed(pages, size, overlap)
    raise ValueError(f"Bilinmeyen chunking stratejisi: {strategy}")
