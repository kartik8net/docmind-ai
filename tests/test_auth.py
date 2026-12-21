import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture
def client():
    return TestClient(main.app)


def test_health_needs_no_key_even_when_auth_is_on(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_API_KEY", "secret")
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_missing_key_is_rejected(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_API_KEY", "secret")
    assert client.get("/documents").status_code == 401


def test_wrong_key_is_rejected(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_API_KEY", "secret")
    assert client.get("/documents", headers={"X-API-Key": "nope"}).status_code == 401


def test_right_key_is_accepted(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_API_KEY", "secret")
    assert client.get("/documents", headers={"X-API-Key": "secret"}).status_code == 200


def test_auth_is_off_when_no_key_is_configured(client, monkeypatch):
    monkeypatch.delenv("DOCMIND_API_KEY", raising=False)
    assert client.get("/documents").status_code == 200


@pytest.mark.parametrize("path", ["/conversations", "/conversations/1/chat", "/conversations/1/chat/stream"])
def test_every_protected_post_route_rejects_a_missing_key(client, monkeypatch, path):
    monkeypatch.setenv("DOCMIND_API_KEY", "secret")
    assert client.post(path, json={"question": "hi"}).status_code == 401


def test_upload_rejects_a_missing_key(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_API_KEY", "secret")
    r = client.post("/documents/upload", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 401