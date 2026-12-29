"""Integration tests for MCPClient against real MCP server subprocesses.

These launch actual MCP server processes over stdio and exercise connection,
tool discovery (including read/write/destructive tags) and tool calls end to
end. MCPClient runs the session on its own background task/thread so the
official ``mcp`` stdio transport works on Windows as well as POSIX.
"""

from __future__ import annotations

import pytest
from agentic_platform.coordinator.mcp_client import MCPClient


@pytest.mark.asyncio
async def test_coding_server_debug_round_trip() -> None:
    client = MCPClient("mcp_servers.coding_server")
    await client.connect()
    try:
        assert client.connected
        tools = {t["name"]: t for t in client.tools}
        assert {"code.generate", "code.debug", "code.test"} <= set(tools)
        assert tools["code.debug"]["tags"] == ["destructive"]
        assert tools["code.generate"]["tags"] == ["write"]

        result = await client.call(
            "code.debug",
            {"language": "python", "code": "print(1 + 1)\n"},
        )
        assert result["returncode"] == 0
        assert "2" in result["stdout"]
        assert result["tags"] == ["destructive"]
    finally:
        await client.close()
        assert not client.connected


@pytest.mark.asyncio
async def test_coding_server_generate_writes_file(tmp_path) -> None:
    client = MCPClient("mcp_servers.coding_server", cwd=str(tmp_path))
    await client.connect()
    try:
        result = await client.call(
            "code.generate",
            {
                "language": "python",
                "code": "x = 1\n",
                "file_path": "out/hello.py",
            },
        )
        assert result["status"] == "written"
        written = tmp_path / "data" / "workspace" / "code" / "out" / "hello.py"
        assert written.read_text() == "x = 1\n"
        assert result["tags"] == ["write"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_search_server_search() -> None:
    client = MCPClient("mcp_servers.search_server")
    await client.connect()
    try:
        tools = {t["name"]: t for t in client.tools}
        assert {"search.search", "search.extract", "search.summarize"} <= set(tools)
        assert all(t["tags"] == ["read"] for t in tools.values())

        result = await client.call(
            "search.search",
            {"query": "tire noise pitch sequence", "top_k": 3},
        )
        assert result["query"] == "tire noise pitch sequence"
        assert result["count"] > 0
        assert result["tags"] == ["read"]
    finally:
        await client.close()
