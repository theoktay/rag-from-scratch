"""Small Turkish-aware text helpers shared by chunking, search and evaluation."""

from __future__ import annotations

import re
import unicodedata

_TR_UPPER = str.maketrans({"I": "ı", "İ": "i"})
_CIRCUMFLEX = str.maketrans({"â": "a", "î": "i", "û": "u", "Â": "a", "Î": "i", "Û": "u"})

# A short stop-word list; enough to keep BM25 from matching on glue words.
STOPWORDS = {
    "ve", "veya", "ile", "bu", "bir", "da", "de", "için", "olarak", "olan", "gibi", "ise",
    "ki", "mi", "mı", "mu", "mü", "ne", "nedir", "nasıl", "hangi", "kadar", "daha", "çok",
    "her", "şu", "o", "en", "ya", "ait", "dair", "göre", "ilgili", "midir", "mıdır",
    "olur", "edilir", "eder", "var", "yok", "the", "of",
}


def tr_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless i rules (Python's str.lower gets 'I' wrong)."""
    return text.translate(_TR_UPPER).lower()


def normalize(text: str) -> str:
    """Lowercase, drop circumflexes, undo line-break hyphenation and collapse whitespace.

    Used to compare a short evidence phrase against PDF-extracted text robustly.
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # "dü-\nzenlediği" -> "düzenlediği"
    text = tr_lower(text).translate(_CIRCUMFLEX)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zçğıöşü0-9]+", normalize(text))
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
