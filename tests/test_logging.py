import logging

from fastapi.testclient import TestClient

from app import main


def test_requests_are_logged(caplog):
    caplog.set_level(logging.INFO, logger="docmind")
    TestClient(main.app).get("/health")
    assert any("GET /health -> 200" in r.getMessage() for r in caplog.records)


def test_api_key_and_query_strings_are_never_logged(caplog, monkeypatch):
    monkeypatch.setenv("DOCMIND_API_KEY", "super-secret-value")
    caplog.set_level(logging.INFO, logger="docmind")
    TestClient(main.app).get("/documents?token=also-secret", headers={"X-API-Key": "super-secret-value"})
    ours = " ".join(r.getMessage() for r in caplog.records if r.name.startswith("docmind"))
    assert "/documents" in ours  # our logger did log something, so the checks below mean something
    assert "super-secret-value" not in ours
    assert "also-secret" not in ours