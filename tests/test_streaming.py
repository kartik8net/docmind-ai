import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main, rag, streaming


@pytest.fixture
def client(monkeypatch, tmp_path):
    import faiss
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db import Base

    chunks = [
        {"chunk_id": "bert::page4_chunk0", "page_number": 4, "doc": "bert", "text": "BERT uses masked LM and NSP pre-training"},
        {"chunk_id": "attention::page5_chunk0", "page_number": 5, "doc": "attention", "text": "we employ h = 8 parallel attention layers"},
    ]
    idx = faiss.IndexFlatL2(3)
    idx.add(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="float32"))
    monkeypatch.setattr(rag, "index", idx)
    monkeypatch.setattr(rag, "chunks", chunks)
    monkeypatch.setattr(rag, "bm25", rag.BM25Okapi([rag.tokenize(c["text"]) for c in chunks]))

    state = {"query_vec": [1.0, 0.0, 0.0], "pieces": ["BERT uses ", "MLM and NSP ", "(bert, Page 4)."]}

    def fake_embed_batch(batch, retries=6):
        class Emb:
            def __init__(self, v):
                self.values = v

        class Res:
            embeddings = [Emb(state["query_vec"]) for _ in batch]

        return Res()

    def fake_stream(prompt):
        yield from state["pieces"]

    monkeypatch.setattr(rag, "embed_batch", fake_embed_batch)
    monkeypatch.setattr(rag, "generate", lambda prompt, **kw: "standalone question")
    monkeypatch.setattr(streaming, "generate_stream", fake_stream)

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(main, "SessionLocal", session_factory)
    monkeypatch.setattr(streaming, "SessionLocal", session_factory)

    c = TestClient(main.app)
    c.state = state
    return c


def parse_events(text):
    events = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        events.append((name, data))
    return events


def stream(client, question):
    cid = client.post("/conversations").json()["id"]
    r = client.post(f"/conversations/{cid}/chat/stream", json={"question": question})
    return cid, r


def test_stream_emits_meta_tokens_then_done_with_sources(client):
    _, r = stream(client, "What tasks does BERT use?")
    assert r.status_code == 200
    events = parse_events(r.text)
    names = [n for n, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert names[1:-1] == ["token"] * 3
    assert "".join(d["text"] for n, d in events if n == "token") == "BERT uses MLM and NSP (bert, Page 4)."
    assert {"doc": "bert", "page": 4} in events[-1][1]["sources"]
    assert 4 in events[-1][1]["pages"]


def test_stream_refusal_sends_no_sources(client):
    client.state["pieces"] = ["I couldn't find this", " in the document."]
    _, r = stream(client, "What tasks does BERT use?")
    done = parse_events(r.text)[-1]
    assert done[0] == "done"
    assert done[1] == {"pages": [], "sources": []}


def test_stream_far_away_question_skips_the_model(client, monkeypatch):
    client.state["query_vec"] = [0.0, 0.0, 50.0]
    calls = []
    monkeypatch.setattr(streaming, "generate_stream", lambda p: calls.append(p) or iter(["no"]))
    _, r = stream(client, "capital of France?")
    events = parse_events(r.text)
    assert calls == []
    assert "".join(d["text"] for n, d in events if n == "token") == rag.NOT_FOUND
    assert events[-1][1] == {"pages": [], "sources": []}


def test_stream_saves_both_messages(client):
    cid, r = stream(client, "What tasks does BERT use?")
    assert r.status_code == 200
    from app.repositories import ConversationRepository

    with main.SessionLocal() as s:
        history = ConversationRepository(s).get_history(cid)
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[1]["content"] == "BERT uses MLM and NSP (bert, Page 4)."


def test_stream_unknown_conversation_is_404(client):
    r = client.post("/conversations/9999/chat/stream", json={"question": "hi"})
    assert r.status_code == 404