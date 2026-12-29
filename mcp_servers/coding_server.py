"""Coding MCP server — generate, debug, test code.

Runs as a separate stdio MCP process. Code runs in a temporary directory with
a time limit and without secret environment variables. This is NOT a sandbox:
the code can still read files and use the network, so running it needs approval.

Tool logic is exposed as module-level ``handle_*`` coroutines so it can be
used both over stdio (production) and directly (tests).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, TypedDict

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("coding-mcp")

WORKSPACE_DIR = Path(os.environ.get("CODING_WORKSPACE_DIR", "data/workspace/code"))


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
        "name": "code.generate",
        "description": "Save source code you have written to a file in the code workspace (relative path).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "description": "Programming language"},
                "code": {"type": "string", "description": "Source code to write"},
                "file_path": {"type": "string", "description": "Relative path inside the code workspace"},
            },
            "required": ["language", "code", "file_path"],
        },
        "tags": ["write"],
    },
    {
        "name": "code.debug",
        "description": "Run code and capture runtime errors for debugging.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "description": "Programming language"},
                "code": {"type": "string", "description": "Source code to debug"},
            },
            "required": ["language", "code"],
        },
        "tags": ["destructive"],
    },
    {
        "name": "code.test",
        "description": "Run tests for a code file and report results.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "description": "Programming language"},
                "code": {"type": "string", "description": "Source code"},
                "test_code": {"type": "string", "description": "Test code to run"},
            },
            "required": ["language", "code", "test_code"],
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


async def handle_code_generate(language: str, code: str, file_path: str) -> dict[str, Any]:
    path = _resolve_in_workspace(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return {
        "status": "written",
        "file_path": str(path),
        "bytes": len(code.encode("utf-8")),
        "tags": ["write"],
    }


_SECRET_NAME = re.compile(r"KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|DATABASE_URL", re.IGNORECASE)


def _clean_env() -> dict[str, str]:
    """The environment without secrets, for code written by the model."""
    return {k: v for k, v in os.environ.items() if not _SECRET_NAME.search(k)}


def _run_sandboxed(language: str, code: str, timeout: int = 15) -> dict[str, Any]:
    workdir = tempfile.mkdtemp(prefix="coding-mcp-")
    file_map: dict[str, tuple[str, list[str]]] = {
        "python": ("script.py", ["python", "script.py"]),
        "javascript": ("script.js", ["node", "script.js"]),
        "ts": ("script.ts", ["npx", "ts-node", "script.ts"]),
        "shell": ("script.sh", ["bash", "script.sh"]),
    }
    filename, cmd = file_map.get(language, ("script.txt", ["cat"]))
    script_path = Path(workdir) / filename
    script_path.write_text(code, encoding="utf-8")

    try:
        proc = subprocess.run(
            cmd,
            check=False,
            cwd=workdir,
            stdin=subprocess.DEVNULL,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
        return {
            "stdout": stdout or "",
            "stderr": f"timed out after {timeout}s",
            "returncode": -1,
            "workdir": workdir,
        }
    except FileNotFoundError as exc:
        return {
            "stdout": "",
            "stderr": f"interpreter not found for {language}: {exc}",
            "returncode": 127,
            "workdir": workdir,
        }
    else:
        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode,
            "workdir": workdir,
        }


async def handle_code_debug(language: str, code: str) -> dict[str, Any]:
    return _run_sandboxed(language, code)


async def handle_code_test(language: str, code: str, test_code: str) -> dict[str, Any]:
    combined = code + "\n\n" + test_code
    return _run_sandboxed(language, combined)


HANDLERS: dict[str, Any] = {
    "code.generate": handle_code_generate,
    "code.debug": handle_code_debug,
    "code.test": handle_code_test,
}


@server.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    tool = TOOL_MAP.get(name)
    if tool is None:
        raise ValueError("unknown tool")  # noqa: TRY003
    tags = list(tool["tags"])

    handler = HANDLERS[name]
    if name == "code.generate":
        result = await handler(
            str(arguments.get("language", "")),
            str(arguments.get("code", "")),
            str(arguments.get("file_path", "")),
        )
    elif name == "code.debug":
        result = await handler(
            str(arguments.get("language", "python")),
            str(arguments.get("code", "")),
        )
    else:  # code.test
        result = await handler(
            str(arguments.get("language", "python")),
            str(arguments.get("code", "")),
            str(arguments.get("test_code", "")),
        )
    result["tags"] = tags
    result["tool"] = name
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
