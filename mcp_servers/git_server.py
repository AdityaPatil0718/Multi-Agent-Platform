"""Git MCP server — repos, branches, commits, pull requests.

Runs as a separate stdio MCP process. ``git.push`` and ``git.pr`` are
tagged ``write``/``destructive`` and require human approval before
execution (architecture rule 5).

Tool logic is exposed as module-level ``handle_*`` coroutines.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any, TypedDict

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("git-mcp")


class ToolManifest(TypedDict):
    name: str
    description: str
    inputSchema: dict[str, object]
    tags: list[str]


TOOLS: list[ToolManifest] = [
    {
        "name": "git.clone",
        "description": "Clone a repository to a local directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Repository URL"},
                "destination": {
                    "type": "string",
                    "description": "Local destination directory",
                },
            },
            "required": ["url", "destination"],
        },
        "tags": ["write"],
    },
    {
        "name": "git.branch",
        "description": "Create or switch to a branch in a repository.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Path to repository"},
                "branch": {"type": "string", "description": "Branch name"},
                "create": {
                    "type": "boolean",
                    "description": "Create the branch if it does not exist",
                    "default": True,
                },
            },
            "required": ["repo_path", "branch"],
        },
        "tags": ["write"],
    },
    {
        "name": "git.commit",
        "description": "Stage and commit changes in a repository.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Path to repository"},
                "message": {"type": "string", "description": "Commit message"},
                "add_all": {
                    "type": "boolean",
                    "description": "Stage all changes before commit",
                    "default": True,
                },
            },
            "required": ["repo_path", "message"],
        },
        "tags": ["write"],
    },
    {
        "name": "git.push",
        "description": "Push a branch to a remote (requires human approval).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Path to repository"},
                "branch": {"type": "string", "description": "Branch to push"},
                "remote": {
                    "type": "string",
                    "description": "Remote name",
                    "default": "origin",
                },
            },
            "required": ["repo_path", "branch"],
        },
        "tags": ["destructive"],
    },
    {
        "name": "git.pr",
        "description": "Open a pull request (requires human approval).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Path to repository"},
                "title": {"type": "string", "description": "Pull request title"},
                "body": {
                    "type": "string",
                    "description": "Pull request body",
                    "default": "",
                },
                "base": {"type": "string", "description": "Base branch", "default": "main"},
                "head": {"type": "string", "description": "Head branch"},
            },
            "required": ["repo_path", "title", "head"],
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


def _git(repo_path: str, *args: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["git", *args],
            check=False,
            cwd=repo_path,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
        return {
            "stdout": stdout or "",
            "stderr": "git command timed out",
            "returncode": -1,
        }
    else:
        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode,
        }


async def handle_git_clone(url: str, destination: str) -> dict[str, Any]:
    result = _git("", "clone", url, destination)
    result["destination"] = destination
    return result


async def handle_git_branch(repo_path: str, branch: str, create: bool = True) -> dict[str, Any]:
    if create:
        return _git(repo_path, "checkout", "-b", branch)
    return _git(repo_path, "checkout", branch)


async def handle_git_commit(repo_path: str, message: str, add_all: bool = True) -> dict[str, Any]:
    if add_all:
        _git(repo_path, "add", "-A")
    return _git(repo_path, "commit", "-m", message)


async def handle_git_push(repo_path: str, branch: str, remote: str = "origin") -> dict[str, Any]:
    return _git(repo_path, "push", remote, branch)


async def handle_git_pr(
    repo_path: str, title: str, head: str, body: str = "", base: str = "main"
) -> dict[str, Any]:
    return {
        "stdout": f"Pull request would be opened: {title}\nbase={base} head={head}\n{body}",
        "stderr": "",
        "returncode": 0,
        "note": "git.pr is a placeholder; wire to GitHub/GitLab API in production",
    }


HANDLERS: dict[str, Any] = {
    "git.clone": handle_git_clone,
    "git.branch": handle_git_branch,
    "git.commit": handle_git_commit,
    "git.push": handle_git_push,
    "git.pr": handle_git_pr,
}


@server.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    tool = TOOL_MAP.get(name)
    if tool is None:
        raise ValueError("unknown tool")  # noqa: TRY003
    tags = list(tool["tags"])

    handler = HANDLERS[name]
    if name == "git.clone":
        result = await handler(
            str(arguments.get("url", "")),
            str(arguments.get("destination", "")),
        )
    elif name == "git.branch":
        result = await handler(
            str(arguments.get("repo_path", "")),
            str(arguments.get("branch", "")),
            bool(arguments.get("create", True)),
        )
    elif name == "git.commit":
        result = await handler(
            str(arguments.get("repo_path", "")),
            str(arguments.get("message", "")),
            bool(arguments.get("add_all", True)),
        )
    elif name == "git.push":
        result = await handler(
            str(arguments.get("repo_path", "")),
            str(arguments.get("branch", "")),
            str(arguments.get("remote", "origin")),
        )
    else:  # git.pr
        result = await handler(
            str(arguments.get("repo_path", "")),
            str(arguments.get("title", "")),
            str(arguments.get("head", "")),
            str(arguments.get("body", "")),
            str(arguments.get("base", "main")),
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
