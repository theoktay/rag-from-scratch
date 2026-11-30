from types import SimpleNamespace

from rag.chunking import chunk_by_article
from rag.generate import NO_ANSWER, Generator, build_user_message, extract_citations


class FakeClient:
    """Stands in for anthropic.Anthropic(); records the call and returns a canned answer."""

    def __init__(self, text: str):
        self.text = text
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=120, output_tokens=30),
        )


def _hits(pages):
    chunks = [c for c in chunk_by_article(pages) if c.article in {"30", "12"}]
    return [(c, 1.0) for c in chunks]


def test_context_is_numbered_with_citations(pages):
    msg = build_user_message("soru?", _hits(pages))
    assert "[1] (KDV md. 30, s. 2)" in msg
    assert "SORU: soru?" in msg


def test_citations_map_back_and_ignore_out_of_range(pages):
    hits = _hits(pages)
    cited = extract_citations("İndirilemez [1]. Ayrıca [1] ve [9].", hits)
    assert [c.article for c in cited] == ["30"]


def test_generator_returns_cited_answer(pages):
    client = FakeClient("Binek otomobil KDV'si indirilemez [1].")
    ans = Generator("claude-haiku-5-5", client=client).answer("Binek otomobil KDV?", _hits(pages))
    assert ans.sources() == ["KDV md. 30, s. 2"]
    assert ans.grounded and not ans.refused
    assert ans.input_tokens == 120
    assert client.calls[0]["model"] == "claude-haiku-5-5"
    assert "YALNIZCA" in client.calls[0]["system"]


def test_refusal_is_detected(pages):
    ans = Generator("m", client=FakeClient(NO_ANSWER)).answer("Asgari ücret?", _hits(pages))
    assert ans.refused and ans.grounded and ans.citations == []


def test_no_hits_means_no_llm_call():
    client = FakeClient("should not be used")
    ans = Generator("m", client=client).answer("?", [])
    assert ans.refused and client.calls == []
