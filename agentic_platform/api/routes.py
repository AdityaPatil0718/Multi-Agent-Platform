"""HTTP routes for the chat API.

Endpoints:
* ``POST /api/chat`` — SSE stream of coordinator events.
* ``GET /api/agents`` — list the specialist agents.
* ``GET /api/sessions`` — list sessions for the current user.
* ``POST /api/sessions`` — create a session.
* ``GET /api/sessions/{id}/messages`` — persisted conversation history.
* ``GET /api/sessions/{id}/approvals`` — tool calls still waiting for a human.
* ``POST /api/approvals/{id}`` — approve or reject a paused tool call. Approving
  runs the tool and streams the final answer as SSE (same events as chat);
  rejecting records the decision and streams a short confirmation.
* ``POST /api/auth/token`` — issue a dev access token (Phase 1; real provider in Phase 9/secrets).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import EventSourceResponse
from pydantic import BaseModel, Field

from agentic_platform.api.deps import CurrentUser
from agentic_platform.coordinator.graph import EVENT_ERROR, Coordinator
from agentic_platform.coordinator.registry import build_default_registry
from agentic_platform.security.auth import create_access_token
from agentic_platform.session.store import ApprovalNotFoundError, ApprovalStateError

router = APIRouter()

# Module-level coordinator (Phase 1/2). Wired into app state in main.py so it
# can be overridden for testing.
coordinator = Coordinator(registry=build_default_registry())


def _event(data: dict[str, object]) -> str:
    return f"data: {json.dumps(data)}\n\n"


class TokenRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)


class ChatRequest(BaseModel):
    task: str = Field(min_length=1, max_length=20_000)
    session_id: str | None = None
    selected_agents: list[str] | None = None
    # Uploaded files attached to this chat (ids from POST /api/documents).
    document_ids: list[str] | None = Field(None, max_length=20)


class SessionRequest(BaseModel):
    task: str
    selected_agents: list[str] | None = None


class ApprovalRequest(BaseModel):
    # Required on purpose: an empty body must never count as "approved".
    approved: bool
    # Optional human edit of the tool arguments (only used when approving).
    arguments: dict[str, Any] | None = None


@router.post("/api/auth/token")
async def issue_token(request: TokenRequest) -> dict[str, str]:
    """Issue an access token (dev: any username is accepted)."""
    return {"access_token": create_access_token(request.username), "token_type": "bearer"}


@router.get("/api/agents")
async def list_agents(current_user: CurrentUser) -> dict[str, list[dict[str, str]]]:
    """List the specialist agents a chat turn can be sent to."""
    del current_user
    return {
        "agents": [
            {"name": entry.name, "description": entry.description}
            for entry in build_default_registry().list()
        ]
    }


@router.get("/api/sessions")
async def list_sessions(current_user: CurrentUser) -> dict[str, list[dict[str, str]]]:
    """List sessions belonging to the current user, newest first."""
    records = coordinator.store.list_sessions(current_user)
    return {
        "sessions": [
            {
                "session_id": record.session_id,
                "user_id": record.user_id,
                "task": record.task,
                "updated_at": record.updated_at,
            }
            for record in records
        ]
    }


@router.post("/api/sessions")
async def create_session(current_user: CurrentUser, request: SessionRequest) -> dict[str, str]:
    """Create a new persistent session for the current user."""
    session_id = str(uuid.uuid4())
    coordinator.store.create_session(session_id, current_user, request.task)
    return {"session_id": session_id}


@router.get("/api/sessions/{session_id}/messages")
async def list_session_messages(session_id: str, current_user: CurrentUser) -> dict[str, object]:
    """Return persisted chat history for one of the current user's sessions."""
    record = coordinator.store.get_session(session_id)
    if record is None or record.user_id != current_user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session not found")
    messages = coordinator.store.list_messages(session_id)
    return {
        "session_id": session_id,
        "messages": [{"role": message.role, "content": message.content} for message in messages],
    }


@router.get("/api/sessions/{session_id}/approvals")
async def list_session_approvals(
    session_id: str, current_user: CurrentUser
) -> dict[str, list[dict[str, object]]]:
    """Return tool calls in this session that are still waiting for approval."""
    record = coordinator.store.get_session(session_id)
    if record is None or record.user_id != current_user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session not found")
    return {
        "approvals": [
            approval.as_dict() for approval in coordinator.store.list_pending_approvals(session_id)
        ]
    }


@router.post("/api/approvals/{approval_id}")
async def decide_approval(
    approval_id: str, current_user: CurrentUser, request: ApprovalRequest
) -> EventSourceResponse:
    """Approve or reject a paused tool call and stream what happens next."""
    try:
        record = coordinator.claim_approval(
            approval_id, current_user, request.approved, request.arguments
        )
    except ApprovalNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ApprovalStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in coordinator.resume(record):
                yield _event(event)
        except Exception as exc:  # noqa: BLE001
            yield _event({"event": EVENT_ERROR, "message": str(exc)})

    return EventSourceResponse(event_stream())


@router.post("/api/chat")
async def chat(current_user: CurrentUser, request: ChatRequest) -> EventSourceResponse:
    """Stream coordinator events as SSE for a chat turn."""
    sid = request.session_id or str(uuid.uuid4())

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in coordinator.run(
                session_id=sid,
                user_id=current_user,
                task=request.task,
                selected_agents=request.selected_agents,
                document_ids=request.document_ids,
            ):
                yield _event(event)
        except Exception as exc:  # noqa: BLE001
            yield _event({"event": EVENT_ERROR, "message": str(exc)})

    return EventSourceResponse(event_stream())


# Expose the coordinator/store for main.py to attach to app state and tests.
__all__ = ["router", "coordinator"]
