import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from app import main, rag


@pytest.fixture
def client(monkeypatch, tmp_path):
    # In-memory index and chunks, fake embeddings, fake LLM: nothing leaves the machine.
    chunks = [
        {"chunk_id": "bert::page4_chunk0", "page_number": 4, "doc": "bert", "text": "BERT uses masked LM and NSP pre-training"},
        {"chunk_id": "attention::page5_chunk0", "page_number": 5, "doc": "attention", "text": "we employ h = 8 parallel attention layers"},
    ]
    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="float32")
    import faiss

    idx = faiss.IndexFlatL2(3)
    idx.add(vecs)
    monkeypatch.setattr(rag, "index", idx)
    monkeypatch.setattr(rag, "chunks", chunks)
    monkeypatch.setattr(rag, "bm25", rag.BM25Okapi([rag.tokenize(c["text"]) for c in chunks]))
    monkeypatch.setattr(rag, "INDEX_PATH", str(tmp_path / "index.faiss"))
    monkeypatch.setattr(rag, "CHUNKS_PATH", str(tmp_path / "chunks.json"))
    monkeypatch.setattr(rag, "DATA_DIR", str(tmp_path))

    state = {"query_vec": [1.0, 0.0, 0.0], "answer": "BERT uses MLM and NSP (bert, Page 4)."}

    def fake_embed_batch(batch, retries=6):
        class Emb:
            def __init__(self, v):
                self.values = v

        class Res:
            embeddings = [Emb(state["query_vec"]) for _ in batch]

        return Res()

    monkeypatch.setattr(rag, "embed_batch", fake_embed_batch)
    monkeypatch.setattr(rag, "generate", lambda prompt, **kw: state["answer"])
    # Fresh DB per test, not the real docmind.db.
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db import Base

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(main, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False))

    c = TestClient(main.app)
    c.state = state
    return c


def new_conversation(c):
    return c.post("/conversations").json()["id"]


def test_chat_returns_answer_and_sources(client):
    cid = new_conversation(client)
    r = client.post(f"/conversations/{cid}/chat", json={"question": "What tasks does BERT use?"})
    assert r.status_code == 200
    body = r.json()
    assert "masked" in body["answer"].lower() or "MLM" in body["answer"]
    assert {"doc": "bert", "page": 4} in body["sources"]


def test_chat_unknown_conversation_is_404(client):
    r = client.post("/conversations/9999/chat", json={"question": "hi"})
    assert r.status_code == 404


def test_far_away_question_is_refused_without_calling_the_model(client, monkeypatch):
    client.state["query_vec"] = [0.0, 0.0, 50.0]  # nowhere near any chunk
    called = []
    monkeypatch.setattr(rag, "generate", lambda prompt, **kw: called.append(prompt) or "should not happen")
    cid = new_conversation(client)
    r = client.post(f"/conversations/{cid}/chat", json={"question": "capital of France?"})
    assert r.status_code == 200
    assert r.json()["answer"] == rag.NOT_FOUND
    assert r.json()["sources"] == []
    assert called == []  # the distance cutoff saved an LLM call


def test_moderately_close_question_is_answered(client):
    # distance to the bert chunk is 0.25 + 0.25 = 0.5, inside the 0.8 cutoff
    client.state["query_vec"] = [0.5, 0.5, 0.0]
    cid = new_conversation(client)
    r = client.post(f"/conversations/{cid}/chat", json={"question": "What tasks does BERT use?"})
    assert r.status_code == 200
    assert r.json()["answer"] != rag.NOT_FOUND


def test_model_refusal_clears_pages_and_sources(client):
    client.state["answer"] = "I couldn't find this in the document."
    cid = new_conversation(client)
    r = client.post(f"/conversations/{cid}/chat", json={"question": "What tasks does BERT use?"})
    assert r.json()["pages"] == []
    assert r.json()["sources"] == []


def test_connection_failure_returns_503_not_500(client, monkeypatch):
    calls = []

    def boom(batch, retries=6):
        calls.append(batch)
        raise httpx.ConnectError("network down")

    monkeypatch.setattr(rag, "embed_batch", boom)
    cid = new_conversation(client)
    r = client.post(f"/conversations/{cid}/chat", json={"question": "anything"})
    assert calls, "the fake was never reached, so this test proves nothing"
    assert r.status_code == 503


def test_upload_rejects_non_pdf(client):
    r = client.post("/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_upload_rejects_duplicate_name(client):
    r = client.post("/documents/upload?name=bert", files={"file": ("bert.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 409


def test_upload_corrupted_pdf_is_422(client):
    r = client.post("/documents/upload", files={"file": ("broken.pdf", b"not a pdf at all", "application/pdf")})
    assert r.status_code == 422


def test_documents_endpoint_lists_papers(client):
    r = client.get("/documents")
    assert r.json()["documents"] == {"bert": 1, "attention": 1}