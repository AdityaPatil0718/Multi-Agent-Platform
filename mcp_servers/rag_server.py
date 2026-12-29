"""RAG MCP server — ingest, retrieve, evaluate knowledge.

Runs as a separate stdio MCP process. Documents are stored as plain text
under a local knowledge base directory; retrieval is keyword-based with
BM25-style scoring using the stdlib only (no external embedding model in
Phase 2).

Tool logic is exposed as module-level ``handle_*`` coroutines.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("rag-mcp")

KB_DIR = Path(os.environ.get("RAG_KB_DIR", "data/kb"))
KB_DIR.mkdir(parents=True, exist_ok=True)


class ToolManifest(TypedDict):
    name: str
    description: str
    inputSchema: dict[str, object]
    tags: list[str]


TOOLS: list[ToolManifest] = [
    {
        "name": "rag.ingest",
        "description": "Ingest a document into the knowledge base.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Unique document id"},
                "content": {"type": "string", "description": "Document text"},
            },
            "required": ["doc_id", "content"],
        },
        "tags": ["write"],
    },
    {
        "name": "rag.retrieve",
        "description": "Retrieve relevant passages for a query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "top_k": {
                    "type": "integer",
                    "description": "Number of results",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        "tags": ["read"],
    },
    {
        "name": "rag.evaluate",
        "description": "Evaluate retrieval quality for a query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "relevant_doc_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Expected relevant doc ids",
                },
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query", "relevant_doc_ids"],
        },
        "tags": ["read"],
    },
]

TOOL_MAP = {t["name"]: t for t in TOOLS}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


_SAFE_DOC_ID = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")


def _doc_path(doc_id: str) -> Path:
    """Path of a knowledge-base document; ids may not contain path separators."""
    if not _SAFE_DOC_ID.match(doc_id) or doc_id in {".", ".."}:
        raise ValueError(f"invalid doc_id: {doc_id!r}")  # noqa: TRY003
    return KB_DIR / f"{doc_id}.txt"


def _load_all() -> dict[str, str]:
    docs: dict[str, str] = {}
    if KB_DIR.exists():
        for path in KB_DIR.glob("*.txt"):
            docs[path.stem] = path.read_text(encoding="utf-8")
    return docs


_STOPWORDS = frozenset(
    [
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i", "in", "is",
    "it", "me", "my", "of", "on", "or", "our", "please", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "you", "your", "about", "can",
    "could", "do", "does", "give", "show", "tell", "summarize", "summary", "explain", "pdf",
    "file", "document", "documents", "doc", "uploaded",
    ]
)
PASSAGE_CHARS = 900
MAX_FALLBACK_PASSAGES = 3


def _query_tokens(query: str) -> list[str]:
    tokens = _tokenize(query)
    return [t for t in tokens if t not in _STOPWORDS] or tokens


def _passages(content: str) -> list[str]:
    """Split a document into ~900 character passages on paragraph boundaries."""
    passages: list[str] = []
    current = ""
    for para in re.split(r"\n\s*\n", content):
        para = para.strip()
        if not para:
            continue
        while len(para) > PASSAGE_CHARS * 2:  # very long paragraph: hard split
            if current:
                passages.append(current)
                current = ""
            passages.append(para[:PASSAGE_CHARS])
            para = para[PASSAGE_CHARS:]
        if current and len(current) + len(para) > PASSAGE_CHARS:
            passages.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        passages.append(current)
    return passages


def _score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    doc_counter = Counter(doc_tokens)
    matches = sum(doc_counter.get(t, 0) for t in query_tokens)
    return matches / max(1, len(query_tokens))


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


async def handle_rag_ingest(doc_id: str, content: str) -> dict[str, Any]:
    path = _doc_path(doc_id)
    path.write_text(content, encoding="utf-8")
    return {
        "status": "ingested",
        "doc_id": doc_id,
        "bytes": len(content.encode("utf-8")),
        "tags": ["write"],
    }


async def handle_rag_retrieve(query: str, top_k: int = 5) -> dict[str, Any]:
    query_tokens = _query_tokens(query)
    docs = _load_all()
    scored: list[tuple[float, str, str]] = []
    for doc_id, content in docs.items():
        for passage in _passages(content):
            score = _score(query_tokens, _tokenize(passage))
            if score > 0:
                scored.append((score, doc_id, passage))
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [
        {"doc_id": doc_id, "score": round(score, 4), "snippet": passage}
        for score, doc_id, passage in scored[: max(1, top_k)]
    ]
    out: dict[str, Any] = {
        "query": query,
        "results": results,
        "count": len(results),
        "documents": sorted(docs),
        "tags": ["read"],
    }
    if not results and docs:
        # Generic asks ("summarize the pdf") match no keywords: give the opening
        # of the most recently added document instead of nothing.
        newest = max(KB_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime).stem
        opening = _passages(docs[newest])[:MAX_FALLBACK_PASSAGES]
        out["results"] = [{"doc_id": newest, "score": 0.0, "snippet": x} for x in opening]
        out["count"] = len(opening)
        out["note"] = "No keyword match; showing the start of the newest document."
    return out


async def handle_rag_evaluate(
    query: str, relevant_doc_ids: list[str], top_k: int = 5
) -> dict[str, Any]:
    relevant = {str(x) for x in relevant_doc_ids}
    query_tokens = _tokenize(query)
    docs = _load_all()
    scored = [
        (_score(query_tokens, _tokenize(content)), doc_id) for doc_id, content in docs.items()
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    retrieved = [
        doc_id for _, doc_id in scored[:top_k] if _score(query_tokens, _tokenize(docs[doc_id])) > 0
    ]
    precision = len([d for d in retrieved if d in relevant]) / max(1, len(retrieved))
    recall = len([d for d in retrieved if d in relevant]) / max(1, len(relevant))
    return {
        "query": query,
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "retrieved": retrieved,
        "relevant": sorted(relevant),
        "tags": ["read"],
    }


HANDLERS: dict[str, Any] = {
    "rag.ingest": handle_rag_ingest,
    "rag.retrieve": handle_rag_retrieve,
    "rag.evaluate": handle_rag_evaluate,
}


@server.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    tool = TOOL_MAP.get(name)
    if tool is None:
        raise ValueError("unknown tool")  # noqa: TRY003
    tags = list(tool["tags"])

    handler = HANDLERS[name]
    if name == "rag.ingest":
        result = await handler(
            str(arguments.get("doc_id", "")),
            str(arguments.get("content", "")),
        )
    elif name == "rag.retrieve":
        result = await handler(
            str(arguments.get("query", "")),
            int(arguments.get("top_k", 5)),
        )
    else:  # rag.evaluate
        result = await handler(
            str(arguments.get("query", "")),
            [str(x) for x in arguments.get("relevant_doc_ids", [])],
            int(arguments.get("top_k", 5)),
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
