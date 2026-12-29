"""Mail MCP server — read, draft, send email.

Runs as a separate stdio MCP process. Drafts go to a local outbox
directory; ``mail.send`` is tagged ``destructive`` and requires human
approval in the agent before it is ever called (architecture rule 5). There
is no SMTP transport yet: an approved send is recorded as ``sent`` in the
local outbox only.

Tool logic is exposed as module-level ``handle_*`` coroutines.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("mail-mcp")

OUTBOX_DIR = Path(os.environ.get("MAIL_OUTBOX_DIR", "data/outbox"))
OUTBOX_DIR.mkdir(parents=True, exist_ok=True)


class ToolManifest(TypedDict):
    name: str
    description: str
    inputSchema: dict[str, object]
    tags: list[str]


TOOLS: list[ToolManifest] = [
    {
        "name": "mail.read",
        "description": "Read emails from the local inbox/outbox.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Max messages to return",
                    "default": 10,
                },
            },
        },
        "tags": ["read"],
    },
    {
        "name": "mail.draft",
        "description": "Draft an email and save it to the outbox.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient address"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email body"},
            },
            "required": ["to", "subject", "body"],
        },
        "tags": ["write"],
    },
    {
        "name": "mail.send",
        "description": "Send a draft email (requires human approval).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "draft_id": {"type": "string", "description": "Draft id to send"},
                "to": {"type": "string", "description": "Recipient address"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email body"},
            },
            "required": ["to", "subject", "body"],
        },
        "tags": ["destructive"],
    },
]

TOOL_MAP = {t["name"]: t for t in TOOLS}


@server.list_tools()  # type: ignore[no-untyped-call, untyped-decorator]
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name=t["name"],
            description=str(t["description"]),
            inputSchema=t["inputSchema"],
            _meta={"tags": list(t["tags"])},
        )
        for t in TOOLS
    ]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _write_record(record: dict[str, Any]) -> None:
    (OUTBOX_DIR / f"{record['id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def _save_draft(to: str, subject: str, body: str) -> dict[str, Any]:
    draft_id = str(uuid.uuid4())
    draft: dict[str, Any] = {
        "id": draft_id,
        "to": to,
        "subject": subject,
        "body": body,
        "status": "draft",
        "created_at": _now_iso(),
    }
    _write_record(draft)
    return draft


def _load_draft(draft_id: str) -> dict[str, Any] | None:
    """Load an existing draft by id; ids from the LLM are never used as paths unchecked."""
    if not _SAFE_ID.match(draft_id):
        return None
    path = OUTBOX_DIR / f"{draft_id}.json"
    if not path.is_file():
        return None
    try:
        loaded: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


async def handle_mail_read(limit: int = 10) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if OUTBOX_DIR.exists():
        for path in sorted(OUTBOX_DIR.glob("*.json")):
            try:
                messages.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
    messages.sort(key=lambda m: str(m.get("created_at", "")), reverse=True)
    page = messages[:limit]
    return {
        "messages": page,
        "count": len(page),
        "tags": ["read"],
    }


async def handle_mail_draft(to: str, subject: str, body: str) -> dict[str, Any]:
    draft = _save_draft(to, subject, body)
    return {
        "status": "drafted",
        "draft": draft,
        "note": "Draft saved; mail.send requires approval before delivery",
        "tags": ["write"],
    }


async def handle_mail_send(draft_id: str, to: str, subject: str, body: str) -> dict[str, Any]:
    """Send a message. The human approval gate sits upstream in the agent.

    There is no SMTP transport in this build, so "send" means: mark the draft
    (or a new record) as ``sent`` in the local outbox. No real email leaves
    this machine, and the result says so.
    """
    record = _load_draft(draft_id) if draft_id else None
    if record is None:
        record = {"id": str(uuid.uuid4()), "created_at": _now_iso()}
    record.update(
        {
            "to": to,
            "subject": subject,
            "body": body,
            "status": "sent",
            "sent_at": _now_iso(),
            "delivery": "local_outbox",
        }
    )
    _write_record(record)
    return {
        "status": "sent",
        "delivery": "local_outbox",
        "real_delivery": False,
        "draft": record,
        "note": "Recorded as sent in the local outbox. No SMTP transport is configured, "
        "so no real email was delivered.",
        "tags": ["destructive"],
    }


HANDLERS: dict[str, Any] = {
    "mail.read": handle_mail_read,
    "mail.draft": handle_mail_draft,
    "mail.send": handle_mail_send,
}


@server.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    tool = TOOL_MAP.get(name)
    if tool is None:
        raise ValueError("unknown tool")  # noqa: TRY003
    tags = list(tool["tags"])

    handler = HANDLERS[name]
    if name == "mail.read":
        result = await handler(int(arguments.get("limit", 10)))
    elif name == "mail.draft":
        result = await handler(
            str(arguments.get("to", "")),
            str(arguments.get("subject", "")),
            str(arguments.get("body", "")),
        )
    else:  # mail.send
        result = await handler(
            str(arguments.get("draft_id", "")),
            str(arguments.get("to", "")),
            str(arguments.get("subject", "")),
            str(arguments.get("body", "")),
        )

    result["tags"] = tags
    return [TextContent(type="text", text=json.dumps(result, indent=2))]


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    anyio.run(main)
