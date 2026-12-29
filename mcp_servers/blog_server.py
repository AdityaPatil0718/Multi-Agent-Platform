"""Blog MCP server — research, write, edit blog posts.

Runs as a separate stdio MCP process.

Tool logic is exposed as module-level ``handle_*`` coroutines.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, TypedDict

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("blog-mcp")

WORKSPACE_DIR = Path(os.environ.get("BLOG_WORKSPACE_DIR", "data/workspace/blog"))


def _resolve_in_workspace(raw_path: str) -> Path:
    """Resolve a model-chosen path inside WORKSPACE_DIR, refusing anything outside.

    This tool runs without a human prompt, so the path must not escape the
    workspace: no absolute paths, no ``..``, no symlink tricks.
    """
    if not raw_path.strip():
        raise ValueError("file_path is required")  # noqa: TRY003
    base = WORKSPACE_DIR.resolve()
    base.mkdir(parents=True, exist_ok=True)
    candidate = (base / raw_path).resolve()
    if candidate == base or base not in candidate.parents:
        raise ValueError(f"path must stay inside the workspace: {raw_path}")  # noqa: TRY003
    return candidate


class ToolManifest(TypedDict):
    name: str
    description: str
    inputSchema: dict[str, object]
    tags: list[str]


TOOLS: list[ToolManifest] = [
    {
        "name": "blog.research",
        "description": "Research a topic and return summarized notes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic to research"},
                "depth": {
                    "type": "string",
                    "description": "Research depth: shallow | deep",
                    "default": "shallow",
                },
            },
            "required": ["topic"],
        },
        "tags": ["read"],
    },
    {
        "name": "blog.write",
        "description": "Write a blog post and save it to a file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Blog post title"},
                "content": {"type": "string", "description": "Blog post content"},
                "file_path": {"type": "string", "description": "Relative path inside the blog workspace"},
            },
            "required": ["title", "content", "file_path"],
        },
        "tags": ["write"],
    },
    {
        "name": "blog.edit",
        "description": "Edit an existing blog post file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path of the post inside the blog workspace"},
                "edit_instructions": {
                    "type": "string",
                    "description": "Instructions for the edit",
                },
            },
            "required": ["file_path", "edit_instructions"],
        },
        "tags": ["write"],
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


async def handle_blog_research(topic: str, depth: str = "shallow") -> dict[str, Any]:
    return {
        "topic": topic,
        "depth": depth,
        "summary": (
            f"Research notes on '{topic}' ({depth} depth): "
            "This is synthesized background material. In production this "
            "calls the Search MCP or a knowledge base."
        ),
        "sources": [],
        "tags": ["read"],
    }


async def handle_blog_write(title: str, content: str, file_path: str) -> dict[str, Any]:
    path = _resolve_in_workspace(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {
        "status": "written",
        "title": title,
        "file_path": str(path),
        "bytes": len(content.encode("utf-8")),
        "tags": ["write"],
    }


async def handle_blog_edit(file_path: str, edit_instructions: str) -> dict[str, Any]:
    path = _resolve_in_workspace(file_path)
    if not path.exists():
        raise FileNotFoundError("blog post not found")  # noqa: TRY003
    existing = path.read_text(encoding="utf-8")
    updated = existing.rstrip() + f"\n\n---\nEdit: {edit_instructions}\n"
    path.write_text(updated, encoding="utf-8")
    return {
        "status": "edited",
        "file_path": str(path),
        "instructions": edit_instructions,
        "tags": ["write"],
    }


HANDLERS: dict[str, Any] = {
    "blog.research": handle_blog_research,
    "blog.write": handle_blog_write,
    "blog.edit": handle_blog_edit,
}


@server.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    tool = TOOL_MAP.get(name)
    if tool is None:
        raise ValueError("unknown tool")  # noqa: TRY003
    tags = list(tool["tags"])

    handler = HANDLERS[name]
    if name == "blog.research":
        result = await handler(
            str(arguments.get("topic", "")),
            str(arguments.get("depth", "shallow")),
        )
    elif name == "blog.write":
        result = await handler(
            str(arguments.get("title", "")),
            str(arguments.get("content", "")),
            str(arguments.get("file_path", "")),
        )
    else:  # blog.edit
        result = await handler(
            str(arguments.get("file_path", "")),
            str(arguments.get("edit_instructions", "")),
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
