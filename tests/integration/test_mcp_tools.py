"""Integration tests for MCP server tool logic.

Exercises the module-level ``handle_*`` coroutines directly (the same
functions the stdio server dispatches to), so tests run reliably without
launching subprocesses.
"""

from __future__ import annotations

import os

import pytest
from mcp_servers import blog_server, coding_server, rag_server
from mcp_servers.coding_server import _run_sandboxed, handle_code_debug, handle_code_generate
from mcp_servers.search_server import handle_search_search, handle_search_summarize


@pytest.mark.asyncio
async def test_coding_debug_handle_runs_code() -> None:
    result = await handle_code_debug("python", "print(1 + 1)\n")
    assert result["returncode"] == 0
    assert "2" in result["stdout"]
    assert result["stderr"] == ""


def test_coding_sandbox_timeout_reports_timeout() -> None:
    result = _run_sandboxed("python", "import time\ntime.sleep(10)\n", timeout=1)
    assert result["returncode"] == -1
    assert "timed out after 1s" in result["stderr"]
    assert isinstance(result["stdout"], str)


@pytest.mark.asyncio
async def test_coding_generate_handle_writes_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(coding_server, "WORKSPACE_DIR", tmp_path / "ws")
    result = await handle_code_generate("python", "x = 1\n", "out/hello.py")
    assert result["status"] == "written"
    assert (tmp_path / "ws" / "out" / "hello.py").read_text() == "x = 1\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_path",
    [
        "../escape.py",
        "out/../../escape.py",
        "/etc/escape.py",
        "",
        ".",
        pytest.param(
            "C:\\escape.py",
            marks=pytest.mark.skipif(os.name != "nt", reason="drive paths only exist on Windows"),
        ),
    ],
)
async def test_unprompted_writers_cannot_leave_their_workspace(
    tmp_path, monkeypatch, bad_path
) -> None:
    """code.generate / blog.write / blog.edit run without approval, so they are confined."""
    monkeypatch.setattr(coding_server, "WORKSPACE_DIR", tmp_path / "code")
    monkeypatch.setattr(blog_server, "WORKSPACE_DIR", tmp_path / "blog")
    with pytest.raises(ValueError):
        await coding_server.handle_code_generate("python", "x = 1\n", bad_path)
    with pytest.raises(ValueError):
        await blog_server.handle_blog_write("t", "body", bad_path)
    with pytest.raises(ValueError):
        await blog_server.handle_blog_edit(bad_path, "tweak")
    assert not (tmp_path / "escape.py").exists()


@pytest.mark.asyncio
async def test_rag_ingest_rejects_path_like_doc_ids(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rag_server, "KB_DIR", tmp_path / "kb")
    (tmp_path / "kb").mkdir()
    with pytest.raises(ValueError):
        await rag_server.handle_rag_ingest("../../outside", "x")
    result = await rag_server.handle_rag_ingest("notes-1", "hello")
    assert result["status"] == "ingested"


@pytest.mark.asyncio
async def test_search_search_handle() -> None:
    result = await handle_search_search("tire noise pitch sequence", top_k=3)
    assert result["query"] == "tire noise pitch sequence"
    assert result["count"] > 0
    assert any(
        "tire" in r["title"].lower() or "tire" in r["snippet"].lower() for r in result["results"]
    )


@pytest.mark.asyncio
async def test_search_summarize_handle() -> None:
    result = await handle_search_summarize("tire noise", top_k=3)
    assert result["query"] == "tire noise"
    assert isinstance(result["summary"], str)
    assert len(result["summary"]) > 0
