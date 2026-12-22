import pytest
from fastapi.testclient import TestClient

import app.security as sec
from app import main


@pytest.fixture(autouse=True)
def clean_limiter():
    sec.reset_rate_limits()
    yield
    sec.reset_rate_limits()


@pytest.fixture
def client():
    return TestClient(main.app)


def test_requests_over_the_limit_get_429(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_RATE_LIMIT", "3")
    codes = [client.get("/documents").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_429_includes_retry_after(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_RATE_LIMIT", "1")
    client.get("/documents")
    r = client.get("/documents")
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1


def test_health_is_never_limited(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_RATE_LIMIT", "1")
    assert all(client.get("/health").status_code == 200 for _ in range(5))


def test_limit_is_off_when_not_configured(client, monkeypatch):
    monkeypatch.delenv("DOCMIND_RATE_LIMIT", raising=False)
    assert all(client.get("/documents").status_code == 200 for _ in range(20))


def test_unauthenticated_requests_count_toward_the_limit(client, monkeypatch):
    monkeypatch.setenv("DOCMIND_API_KEY", "secret")
    monkeypatch.setenv("DOCMIND_RATE_LIMIT", "2")
    codes = [client.get("/documents").status_code for _ in range(3)]
    assert codes == [401, 401, 429]


def test_window_expires(client, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(sec, "_now", lambda: clock["now"])
    monkeypatch.setenv("DOCMIND_RATE_LIMIT", "1")
    assert client.get("/documents").status_code == 200
    assert client.get("/documents").status_code == 429
    clock["now"] += 61
    assert client.get("/documents").status_code == 200