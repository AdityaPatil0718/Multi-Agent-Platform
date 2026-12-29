"""Document upload for the RAG knowledge base.

``POST /api/documents`` accepts a PDF, TXT or MD file, extracts its text and
stores it in the knowledge-base directory that the RAG MCP server searches.
``GET /api/documents`` lists what is indexed.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import APIRouter, File, HTTPException, UploadFile

from agentic_platform.api.deps import CurrentUser
from agentic_platform.config import settings

router = APIRouter()

ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}
MAX_TEXT_CHARS = 2_000_000
_CHUNK = 1024 * 1024


def kb_dir() -> Path:
    path = Path(settings.rag_kb_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_doc_id(filename: str, data: bytes) -> str:
    """Safe id (``[A-Za-z0-9_.-]``) from the file name plus a short content hash."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(filename).stem).strip("-")[:60] or "document"
    return f"{stem}-{hashlib.sha256(data).hexdigest()[:8]}"


def extract_pdf_text(data: bytes, max_pages: int) -> tuple[str, int]:
    """Return ``(text, page_count)`` of a PDF; raises ``ValueError`` with a user message."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("This PDF is password protected. Remove the password and try again.")
        pages = len(reader.pages)
        if pages > max_pages:
            raise ValueError(f"This PDF has {pages} pages; the limit is {max_pages}.")
        parts: list[str] = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(f"[page {number}]\n{text}")
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError("This file could not be read as a PDF.") from exc
    return "\n\n".join(parts), pages


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    data = bytearray()
    while chunk := await upload.read(_CHUNK):
        data.extend(chunk)
        if len(data) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"File is larger than {settings.max_upload_mb} MB.",
            )
    return bytes(data)


@router.post("/api/documents")
async def upload_document(
    current_user: CurrentUser,
    file: Annotated[UploadFile, File()],
) -> dict[str, object]:
    """Index an uploaded PDF/TXT/MD file so the RAG agent can answer from it."""
    filename = file.filename or "document"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Only PDF, TXT and MD files are supported.",
        )
    data = await _read_limited(file, settings.max_upload_mb * 1024 * 1024)
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")

    pages: int | None = None
    try:
        if suffix == ".pdf":
            if not data.startswith(b"%PDF"):
                raise ValueError("This file is not a valid PDF.")  # noqa: TRY301
            text, pages = await anyio.to_thread.run_sync(
                extract_pdf_text, data, settings.max_pdf_pages
            )
        else:
            text = data.decode("utf-8", errors="replace")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    text = text.strip()
    if not text:
        raise HTTPException(
            status_code=422,
            detail="No text found. Scanned or image-only PDFs need OCR, which is not supported yet.",
        )
    text = text[:MAX_TEXT_CHARS]
    doc_id = make_doc_id(filename, data)
    (kb_dir() / f"{doc_id}.txt").write_text(f"{filename}\n\n{text}", encoding="utf-8")
    return {
        "doc_id": doc_id,
        "filename": filename,
        "pages": pages,
        "chars": len(text),
        "words": len(text.split()),
        "uploaded_by": current_user,
    }


@router.get("/api/documents")
async def list_documents(current_user: CurrentUser) -> dict[str, list[dict[str, object]]]:
    """List indexed documents (newest first)."""
    del current_user
    files = sorted(kb_dir().glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {"documents": [{"doc_id": f.stem, "bytes": f.stat().st_size} for f in files]}
