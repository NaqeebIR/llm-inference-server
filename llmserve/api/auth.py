"""Authentication: a Bearer token that is either an API key or a JWT.

* API keys are long-lived secrets (configured via LLMS_API_KEYS).
* ``POST /auth/token`` trades an API key for a short-lived JWT, so a browser
  or mobile client never has to hold the long-lived key.
"""

from __future__ import annotations

import hashlib
import hmac
import time

import jwt
from fastapi import Request

from ..config import Settings
from .errors import APIError


def key_id(api_key: str) -> str:
    """Stable, non-secret identifier for a key (used for rate limiting and logs)."""
    return "key_" + hashlib.sha256(api_key.encode()).hexdigest()[:12]


def check_api_key(settings: Settings, candidate: str) -> bool:
    return any(hmac.compare_digest(candidate.encode(), k.encode()) for k in settings.api_keys)


def issue_jwt(settings: Settings, subject: str) -> tuple[str, int]:
    ttl = settings.jwt_expire_minutes * 60
    now = int(time.time())
    token = jwt.encode({"sub": subject, "iat": now, "exp": now + ttl}, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, ttl


def authenticate(request: Request) -> str:
    """FastAPI dependency. Returns the caller's subject id."""
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        return "anonymous:" + (request.client.host if request.client else "unknown")

    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise APIError(401, "Missing bearer token. Send 'Authorization: Bearer <api key or JWT>'.", "authentication_error", "missing_token")

    if check_api_key(settings, token):
        return key_id(token)
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        return str(claims["sub"])
    except jwt.ExpiredSignatureError:
        raise APIError(401, "Token expired.", "authentication_error", "token_expired") from None
    except jwt.PyJWTError:
        raise APIError(401, "Invalid API key or token.", "authentication_error", "invalid_token") from None
