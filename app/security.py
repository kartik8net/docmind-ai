import hmac
import os

from fastapi import Header, HTTPException


def require_api_key(x_api_key: str | None = Header(default=None)):
    """Reject requests without the right X-API-Key header.

    If DOCMIND_API_KEY is not set, auth is disabled (local development).
    """
    expected = os.getenv("DOCMIND_API_KEY")
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
