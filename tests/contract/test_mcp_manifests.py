"""MCP contract tests.

Verifies each dedicated MCP server exposes its expected tools with proper
manifests (name, description, inputSchema) and read/write/destructive tags
(architecture rule 5). Tests read the server module's ``TOOLS`` manifest
directly — no stdio subprocess required — so they run reliably on any
platform. The stdio transport itself is exercised by the MCP client in
production (Linux CI).
"""

from __future__ import annotations

import importlib

import pytest

# server_module -> expected tool names
EXPECTED_TOOLS = {
    "mcp_servers.coding_server": {"code.generate", "code.debug", "code.test"},
    "mcp_servers.git_server": {
        "git.clone",
        "git.branch",
        "git.commit",
        "git.push",
        "git.pr",
    },
    "mcp_servers.blog_server": {"blog.research", "blog.write", "blog.edit"},
    "mcp_servers.rag_server": {"rag.ingest", "rag.retrieve", "rag.evaluate"},
    "mcp_servers.mail_server": {"mail.read", "mail.draft", "mail.send"},
    "mcp_servers.search_server": {"search.search", "search.extract", "search.summarize"},
}

# Tools tagged write/destructive (gated for human approval).
GATED_TOOLS = {
    "code.generate",
    "git.clone",
    "git.branch",
    "git.commit",
    "git.push",
    "git.pr",
    "blog.write",
    "blog.edit",
    "rag.ingest",
    "mail.draft",
    "mail.send",
}


def _server_manifest(server_module: str) -> dict[str, dict]:
    mod = importlib.import_module(server_module)
    return {str(t["name"]): t for t in mod.TOOLS}


@pytest.mark.parametrize("server_module", sorted(EXPECTED_TOOLS))
def test_server_manifest_names_and_tags(server_module):
    manifest = _server_manifest(server_module)
    expected = EXPECTED_TOOLS[server_module]
    assert set(manifest) == expected, f"{server_module}: manifest {set(manifest)} != {expected}"
    for name, tool in manifest.items():
        assert tool["description"], f"{server_module}/{name}: missing description"
        assert "inputSchema" in tool, f"{server_module}/{name}: missing inputSchema"
        assert isinstance(tool["inputSchema"], dict)
        tags = tool.get("tags", [])
        assert tags, f"{server_module}/{name}: missing tool tag"
        assert all(tag in {"read", "write", "destructive"} for tag in tags), (
            f"{server_module}/{name}: invalid tags {tags}"
        )


@pytest.mark.parametrize("server_module", sorted(EXPECTED_TOOLS))
def test_gated_tools_tagged_write_or_destructive(server_module):
    manifest = _server_manifest(server_module)
    for name in GATED_TOOLS:
        if name in manifest:
            tags = [str(t) for t in manifest[name].get("tags", [])]
            assert "write" in tags or "destructive" in tags, (
                f"{server_module}/{name}: gated tool must be write/destructive, got {tags}"
            )
