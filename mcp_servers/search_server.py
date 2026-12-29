"""Search MCP server — search, extract, summarize web content.

Runs as a separate stdio MCP process. ``SEARCH_PROVIDER=serper`` searches
Google through serper.dev (``SERPER_API_KEY``). ``SEARCH_PROVIDER=gemini`` (or unset
with a ``GEMINI_API_KEY``) searches the live web through Gemini's Google Search
grounding; ``stub`` uses a small offline sample index. All tools are ``read``.

Tool logic is exposed as module-level ``handle_*`` coroutines.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, TypedDict

import anyio
import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("search-mcp")

# Canned offline index so the server works without any API key.
_DOCS: list[dict[str, str]] = [
    {
        "url": "https://example.com/tire-noise",
        "title": "How tread pitch sequences affect tire noise",
        "content": (
            "Tire noise is strongly influenced by tread pitch sequence. "
            "Varying the pitch lengths around the tire circumference breaks up "
            "the tonal noise components, reducing the whine at specific "
            "frequencies. Computer-optimized pitch sequences can lower "
            "cabin noise by several decibels."
        ),
    },
    {
        "url": "https://example.com/git-best-practices",
        "title": "Git best practices for teams",
        "content": (
            "Use feature branches, squash before merge, write conventional "
            "commit messages, and protect the main branch with pull-request "
            "reviews. Never push directly to main."
        ),
    },
    {
        "url": "https://example.com/email-deliverability",
        "title": "Email deliverability guide",
        "content": (
            "To improve deliverability, authenticate with SPF/DKIM/DMARC, "
            "keep a clean sending domain, avoid spammy subject lines, and "
            "warm up new IP addresses gradually."
        ),
    },
]


class ToolManifest(TypedDict):
    name: str
    description: str
    inputSchema: dict[str, object]
    tags: list[str]


TOOLS: list[ToolManifest] = [
    {
        "name": "search.search",
        "description": "Search the web and return results.",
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
        "name": "search.extract",
        "description": "Extract readable content from a web page URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Page URL"},
            },
            "required": ["url"],
        },
        "tags": ["read"],
    },
    {
        "name": "search.summarize",
        "description": "Summarize search results for a query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
        "tags": ["read"],
    },
]

TOOL_MAP = {t["name"]: t for t in TOOLS}


def _search_docs(query: str, top_k: int) -> list[dict[str, object]]:
    q = query.lower()
    scored = []
    for doc in _DOCS:
        hay = (doc["title"] + " " + doc["content"]).lower()
        score = sum(1 for term in q.split() if term in hay)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[dict[str, object]] = []
    for score, doc in scored[:top_k]:
        out.append(
            {
                "url": doc["url"],
                "title": doc["title"],
                "snippet": doc["content"][:200],
                "score": score,
            }
        )
    return out


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
STUB_NOTE = "Live web search is off (SEARCH_PROVIDER=stub): only sample pages were searched."
MAX_SOURCES = 5


def _live_search_enabled() -> bool:
    provider = os.environ.get("SEARCH_PROVIDER", "").strip().lower()
    return provider in {"", "auto", "gemini"} and bool(os.environ.get("GEMINI_API_KEY"))


def parse_grounded(data: dict[str, Any]) -> dict[str, Any]:
    """Answer text and web sources from a grounded ``generateContent`` reply."""
    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    answer = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    sources: dict[str, str] = {}
    for chunk in (candidate.get("groundingMetadata") or {}).get("groundingChunks") or []:
        web = chunk.get("web") or {}
        if web.get("uri"):
            sources.setdefault(web["uri"], web.get("title") or "source")
    if not answer:
        return {"error": "The search returned no answer."}
    return {
        "answer": answer,
        "sources": [{"title": t, "url": u} for u, t in list(sources.items())[:MAX_SOURCES]],
    }


async def _google_search(query: str) -> dict[str, Any]:
    model = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite").removeprefix("models/")
    now = datetime.now().astimezone().strftime("%A %d %B %Y, %H:%M %Z")
    payload = {
        "systemInstruction": {
            "parts": [{"text": f"It is now {now}. Search the web and answer with dated facts."}]
        },
        "contents": [{"role": "user", "parts": [{"text": query}]}],
        "tools": [{"google_search": {}}],
    }
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.post(
                GEMINI_URL.format(model=model),
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json=payload,
            )
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"error": f"Web search request failed: {type(exc).__name__}"}
    if response.status_code >= 400:
        message = str((data.get("error") or {}).get("message", ""))[:300]
        return {"error": f"Web search failed ({response.status_code}): {message}"}
    return parse_grounded(data)


SERPER_URL = "https://google.serper.dev/search"


def _use_serper() -> bool:
    return os.environ.get("SEARCH_PROVIDER", "").strip().lower() == "serper"


def parse_serper(data: dict[str, Any], top_k: int) -> dict[str, Any]:
    """Direct answer, result snippets and source links from a Serper reply."""
    organic = [r for r in data.get("organic") or [] if r.get("link")][:top_k]
    out: dict[str, Any] = {}
    # Google's direct answer (weather, prices, ...) when there is one.
    for key in ("answerBox", "knowledgeGraph"):
        if data.get(key):
            out[key] = data[key]
    out["results"] = [
        {k: str(r[k])[:400] for k in ("title", "snippet", "date") if r.get(k)} for r in organic
    ]
    if not organic and len(out) == 1:
        return {"error": "Serper returned no results."}
    out["sources"] = [{"title": r.get("title") or "source", "url": r["link"]} for r in organic]
    return out


async def _serper_search(query: str, top_k: int) -> dict[str, Any]:
    key = os.environ.get("SERPER_API_KEY", "").strip()
    if not key:
        return {"error": "SEARCH_PROVIDER=serper but SERPER_API_KEY is empty in .env."}
    top_k = min(max(top_k, 1), MAX_SOURCES)
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.post(
                SERPER_URL, headers={"X-API-KEY": key}, json={"q": query}
            )
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"error": f"Serper request failed: {type(exc).__name__}"}
    if response.status_code >= 400:
        message = str(data.get("message", ""))[:300]
        return {"error": f"Serper search failed ({response.status_code}): {message}"}
    return parse_serper(data, top_k)


def _extract(url: str) -> dict[str, Any]:
    for doc in _DOCS:
        if doc["url"] == url:
            return {"url": url, "title": doc["title"], "content": doc["content"]}
    return {"url": url, "title": "", "content": "", "error": "not found"}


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


async def handle_search_search(query: str, top_k: int = 5) -> dict[str, Any]:
    if _use_serper():
        return {"query": query, **await _serper_search(query, top_k), "tags": ["read"]}
    if _live_search_enabled():
        return {"query": query, **await _google_search(query), "tags": ["read"]}
    results = _search_docs(query, top_k)
    return {
        "query": query,
        "results": results,
        "count": len(results),
        "note": STUB_NOTE,
        "tags": ["read"],
    }


async def handle_search_extract(url: str) -> dict[str, Any]:
    return {"url": url, "tags": ["read"], **_extract(url)}


async def handle_search_summarize(query: str, top_k: int = 5) -> dict[str, Any]:
    if _use_serper() or _live_search_enabled():
        return await handle_search_search(query, top_k)
    results = _search_docs(query, top_k)
    summary = (
        f"Summary for '{query}': " + " ".join(str(r["snippet"]) for r in results[:3])
        or "No relevant results found."
    )
    return {
        "query": query,
        "summary": summary,
        "sources": [r["url"] for r in results],
        "tags": ["read"],
    }


HANDLERS: dict[str, Any] = {
    "search.search": handle_search_search,
    "search.extract": handle_search_extract,
    "search.summarize": handle_search_summarize,
}


@server.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    tool = TOOL_MAP.get(name)
    if tool is None:
        raise ValueError("unknown tool")  # noqa: TRY003
    tags = list(tool["tags"])

    handler = HANDLERS[name]
    if name == "search.search":
        result = await handler(
            str(arguments.get("query", "")),
            int(arguments.get("top_k", 5)),
        )
    elif name == "search.extract":
        result = await handler(str(arguments.get("url", "")))
    else:  # search.summarize
        result = await handler(
            str(arguments.get("query", "")),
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
