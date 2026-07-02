"""FastAPI application entrypoint for the local RAG service."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from sqlalchemy import text

from app.api import chat, documents, search
from app.config import settings
from app.database import engine
from app.schemas import HealthResponse
from app.services.ollama_service import is_reachable


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Ensure the local upload directory exists. Schema management is handled
    by Alembic migrations (see migrations/), not created here, so that the
    database schema stays under version control."""
    Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Local RAG (FastAPI + pgvector + Ollama)",
    description=(
        "A fully local Retrieval-Augmented Generation service: documents are "
        "chunked and embedded with Ollama, stored in PostgreSQL/pgvector, and "
        "questions are answered by a local Ollama chat model grounded in "
        "retrieved context. No paid or external APIs are used."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    """Reports whether the database and Ollama are reachable. Always returns
    200 so it's safe to use as a liveness probe; check the body for details."""
    db_ok = True
    detail = None
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        db_ok = False
        detail = f"database error: {exc}"

    ollama_ok = is_reachable()
    if not ollama_ok and detail is None:
        detail = "ollama is not reachable at " + settings.OLLAMA_BASE_URL

    return HealthResponse(
        status="ok" if (db_ok and ollama_ok) else "degraded",
        database=db_ok,
        ollama=ollama_ok,
        detail=detail,
    )


app.include_router(documents.router)
app.include_router(search.router)
app.include_router(chat.router)
