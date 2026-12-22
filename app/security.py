import hmac
import os
import threading
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request


def require_api_key(x_api_key: str | None = Header(default=None)):
    """Reject requests without the right X-API-Key header.

    If DOCMIND_API_KEY is not set, auth is disabled (local development).
    """
    expected = os.getenv("DOCMIND_API_KEY")
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


_hits: dict = defaultdict(deque)
_lock = threading.Lock()
WINDOW_SECONDS = 60.0


def _now() -> float:
    return time.monotonic()


def reset_rate_limits() -> None:
    with _lock:
        _hits.clear()


def rate_limit(request: Request):
    """Allow DOCMIND_RATE_LIMIT requests per minute per client IP. 0 or unset turns it off."""
    limit = int(os.getenv("DOCMIND_RATE_LIMIT", "0") or 0)
    if limit <= 0:
        return
    ip = request.client.host if request.client else "unknown"
    now = _now()
    with _lock:
        q = _hits[ip]
        while q and now - q[0] > WINDOW_SECONDS:
            q.popleft()
        if len(q) >= limit:
            retry = max(1, int(WINDOW_SECONDS - (now - q[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded, try again later",
                headers={"Retry-After": str(retry)},
            )
        q.append(now)
