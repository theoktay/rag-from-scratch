"""Load source documents into pages, keeping file and page number for citations."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import SOURCES


@dataclass
class Page:
    source: str  # short label, e.g. "KDV"
    file: str
    page: int  # 1-based
    text: str


def download_sources(data_dir: Path, force: bool = False) -> list[Path]:
    """Download the statutes listed in config.SOURCES into data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for src in SOURCES:
        target = data_dir / src["file"]
        if target.exists() and not force:
            print(f"✓ {target.name} zaten var")
            paths.append(target)
            continue
        print(f"↓ {src['name']} indiriliyor…")
        req = urllib.request.Request(src["url"], headers={"User-Agent": "Mozilla/5.0 rag-from-scratch"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
        except Exception as exc:  # network errors, 403, etc.
            raise SystemExit(
                f"İndirilemedi: {src['url']} ({exc}).\n"
                f"Elle indirip '{target}' olarak kaydedin: {src['page_url']}"
            ) from exc
        if not data.startswith(b"%PDF"):
            raise SystemExit(f"{src['url']} PDF döndürmedi. Elle indirin: {src['page_url']}")
        target.write_bytes(data)
        paths.append(target)
    return paths


def _label_for(path: Path) -> str:
    for src in SOURCES:
        if src["file"] == path.name:
            return src["label"]
    return path.stem


def load_pdf(path: Path, label: str | None = None) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    label = label or _label_for(path)
    return [
        Page(source=label, file=path.name, page=i + 1, text=page.extract_text() or "")
        for i, page in enumerate(reader.pages)
    ]


def load_text(path: Path, label: str | None = None) -> list[Page]:
    return [Page(source=label or path.stem, file=path.name, page=1, text=path.read_text(encoding="utf-8"))]


def load_dir(data_dir: Path) -> list[Page]:
    """Load every .pdf/.txt/.md file in data_dir (sorted for reproducibility)."""
    pages: list[Page] = []
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() == ".pdf":
            pages.extend(load_pdf(path))
        elif path.suffix.lower() in {".txt", ".md"}:
            pages.extend(load_text(path))
    if not pages:
        raise SystemExit(f"{data_dir} içinde doküman yok. Önce: python -m rag download")
    return pages
