from fastapi.testclient import TestClient

from rag import api
from rag.generate import Generator
from rag.pipeline import RAG
from tests.test_generate import FakeClient


def test_ask_endpoint(monkeypatch, searcher):
    fake = RAG(searcher, Generator("m", client=FakeClient("Örtülü sermaye sayılır [1].")), k=3)
    monkeypatch.setattr(api, "get_rag", lambda: fake)
    client = TestClient(api.app)

    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/ask", json={"question": "Öz sermayenin üç katını aşan ortak borcu nedir?", "mode": "bm25"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert body["sources"][0]["citation"].startswith("KVK md. 12")


def test_ask_validates_input(monkeypatch):
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": "x"}).status_code == 422
