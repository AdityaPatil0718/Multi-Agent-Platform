"""FastAPI dependencies for authentication."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from agentic_platform.security.auth import decode_access_token, extract_bearer_token


async def get_current_user(authorization: str | None = Header(default=None)) -> str:
    """Return the authenticated user_id from a Bearer JWT, or raise 401."""
    token = extract_bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_access_token(token)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="token missing subject",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return str(user_id)


CurrentUser = Annotated[str, Depends(get_current_user)]
