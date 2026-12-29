"""Upload a PDF over HTTP, then retrieve from it through the RAG server."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from agentic_platform.config import settings
from agentic_platform.coordinator.registry import build_default_registry
from agentic_platform.main import create_app
from agentic_platform.security.auth import create_access_token
from httpx import ASGITransport, AsyncClient
from mcp_servers import rag_server
from pypdf import PdfWriter

HTTP_OK = 200
HTTP_UNAUTHORIZED = 401
HTTP_TOO_LARGE = 413
HTTP_UNSUPPORTED = 415
HTTP_UNPROCESSABLE = 422


def _blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _text_pdf(text: str) -> bytes:
    """Minimal one-page PDF with real extractable text."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncClient:
    monkeypatch.setattr(settings, "rag_kb_dir", str(tmp_path / "kb"))
    monkeypatch.setattr(rag_server, "KB_DIR", tmp_path / "kb")
    return AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://test")


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token('aditya')}"}


@pytest.mark.asyncio
async def test_pdf_upload_is_indexed_and_retrievable(client: AsyncClient) -> None:
    pdf = _text_pdf("Tire cavity resonance occurs near 220 Hz")
    res = await client.post(
        "/api/documents", headers=_auth(), files={"file": ("tire notes.pdf", pdf, "application/pdf")}
    )
    assert res.status_code == HTTP_OK, res.text
    body = res.json()
    assert body["pages"] == 1
    assert body["doc_id"].startswith("tire-notes-")

    found = await rag_server.handle_rag_retrieve("cavity resonance frequency")
    assert found["count"] == 1
    assert "220 Hz" in found["results"][0]["snippet"]
    assert found["results"][0]["doc_id"] == body["doc_id"]

    listing = await client.get("/api/documents", headers=_auth())
    assert [d["doc_id"] for d in listing.json()["documents"]] == [body["doc_id"]]


@pytest.mark.asyncio
async def test_generic_question_falls_back_to_newest_document(client: AsyncClient) -> None:
    await client.post(
        "/api/documents", headers=_auth(), files={"file": ("n.txt", b"alpha beta gamma", "text/plain")}
    )
    found = await rag_server.handle_rag_retrieve("summarize the pdf")
    assert found["count"] == 1
    assert "newest document" in found["note"]


@pytest.mark.asyncio
async def test_long_document_returns_the_matching_passage(client: AsyncClient) -> None:
    filler = "\n\n".join(f"Paragraph {i} about nothing in particular." * 8 for i in range(60))
    text = filler + "\n\nThe warranty period is exactly 36 months.\n\n" + filler
    await client.post(
        "/api/documents", headers=_auth(), files={"file": ("w.md", text.encode(), "text/markdown")}
    )
    found = await rag_server.handle_rag_retrieve("warranty period months", top_k=1)
    assert "36 months" in found["results"][0]["snippet"]
    assert len(found["results"][0]["snippet"]) < 2000  # noqa: PLR2004


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "data", "status"),
    [
        ("evil.exe", b"MZ", HTTP_UNSUPPORTED),
        ("fake.pdf", b"not a pdf", HTTP_UNPROCESSABLE),
        ("empty.txt", b"", 400),
        ("scan.pdf", _blank_pdf(), HTTP_UNPROCESSABLE),
    ],
)
async def test_bad_uploads_are_refused(
    client: AsyncClient, name: str, data: bytes, status: int
) -> None:
    res = await client.post("/api/documents", headers=_auth(), files={"file": (name, data)})
    assert res.status_code == status
    assert not list(Path(settings.rag_kb_dir).glob("*.txt"))


@pytest.mark.asyncio
async def test_upload_requires_auth_and_respects_size_limit(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = await client.post("/api/documents", files={"file": ("a.txt", b"x")})
    assert res.status_code == HTTP_UNAUTHORIZED
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    res = await client.post("/api/documents", headers=_auth(), files={"file": ("a.txt", b"x")})
    assert res.status_code == HTTP_TOO_LARGE


def test_pdf_and_document_words_route_to_rag() -> None:
    registry = build_default_registry()
    assert registry.route("summarize the pdf") == "rag"
    assert registry.route("what does the document say about warranty") == "rag"
