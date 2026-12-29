"""FastAPI application factory.

Phase 1 exposes the chat, sessions and approval API routes. Evaluation,
observability and cost routes are added in later phases.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from agentic_platform.api.documents import router as documents_router
from agentic_platform.api.routes import router as api_router
from agentic_platform.config import settings
from agentic_platform.structured_logging import get_logger, setup_logging

logger = get_logger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# The MCP servers are subprocesses that read plain environment variables
# (SEARCH_PROVIDER, SERPER_API_KEY, ...), so ``.env`` must be exported to them.
load_dotenv(".env")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    setup_logging(settings.log_level)
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Multi-Agent Platform backend",
    )

    app.include_router(api_router)
    app.include_router(documents_router)

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        """Liveness/readiness probe."""
        return {
            "status": "ok",
            "service": settings.app_name,
            "version": settings.app_version,
        }

    # Mounted last so it never shadows /api or /health. Same origin: no CORS needed.
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    logger.info(
        "application_started",
        extra={
            "app": settings.app_name,
            "version": settings.app_version,
            "env": settings.env,
        },
    )
    return app


app = create_app()
