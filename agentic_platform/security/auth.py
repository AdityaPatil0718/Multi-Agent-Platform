"""JWT authentication.

Issues and verifies access tokens. The secret/algorithm/expiry come from
:mod:`agentic_platform.config.settings` (never hard-coded).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from agentic_platform.config import settings

ALGORITHM = settings.jwt_algorithm


def create_access_token(subject: str, expires_minutes: int | None = None) -> str:
    """Create a signed JWT access token for *subject* (user_id)."""
    expires = expires_minutes or settings.jwt_access_token_expire_minutes
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": now,
        "exp": now + timedelta(minutes=expires),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify and decode an access token, returning its claims."""
    return jwt.decode(token, settings.jwt_secret_key, algorithms=[ALGORITHM])


def extract_bearer_token(authorization: str | None) -> str | None:
    """Extract the bearer token from an ``Authorization`` header."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    return authorization.split(" ", 1)[1]
