"""FastAPI application entry point."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.v1.routers import api_router
from app.core.config import get_settings, validate_settings
from app.core.logging import setup_logging
from app.db.session import Base, get_engine
from app.rag import vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    s = get_settings()
    storage = Path(s.storage_dir)
    (storage / "docstore").mkdir(parents=True, exist_ok=True)
    engine = get_engine()
    from importlib import import_module as _im
    _im("app.models.models")  # register tables

    # Dev/test bootstrap only. Production schema is owned by Alembic; running
    # create_all there would mask missing or drifted migrations.
    if not s.is_production:
        Base.metadata.create_all(engine)
    _ensure_pgvector(engine, create_schema=not s.is_production)
    app.state.settings = s
    yield


def _ensure_pgvector(engine, create_schema: bool = True) -> None:
    """Best-effort pgvector setup.

    Development/test create the additive column and HNSW index too, so a local
    PostgreSQL gains SQL vector ranking without running Alembic. Production
    leaves the schema to Alembic and only ensures the extension exists. Any
    failure downgrades retrieval to the JSON path.
    """
    if not vector_store.is_postgres(engine):
        return
    if create_schema:
        vector_store.ensure_pgvector_schema(engine)
        return
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        vector_store.pgvector_available(engine, refresh=True)
    except Exception:  # noqa: BLE001 - retrieval falls back to JSON
        logging.getLogger("documind.vectors").warning(
            "pgvector extension is not available; retrieval falls back to JSON embeddings"
        )


settings = get_settings()
# Fail closed at import time: a production process must never start with a
# placeholder signing key, a non-Postgres database, or mock providers.
validate_settings(settings)

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="RAG document question-answering platform with grounded answers and citations.",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    # Diagnostics: never include body contents; only structural info.
    ct = request.headers.get("content-type", "<none>")
    clen = request.headers.get("content-length", "?")
    issues = "; ".join(
        f"{e.get('type')}:{'.'.join(str(p) for p in e.get('loc', []))}"
        for e in exc.errors()[:5]
    )
    logging.getLogger("documind.http").warning(
        "422 on %s %s ct=%s length=%s issues=%s", request.method, request.url.path, ct, clen, issues
    )
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request data."},
    )


@app.exception_handler(Exception)
async def on_unhandled(request: Request, exc: Exception):
    # never leak stack traces or DB internals
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.get("/api/health")
def health():
    return {"status": "ok", "service": settings.app_name, "version": settings.version}


@app.get("/api/ready")
def readiness(request: Request):
    from app.db.session import get_engine, get_session_factory

    engine = get_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db = "ok"
    except Exception:
        db = "unavailable"
    s = app.state.settings if hasattr(app.state, "settings") else settings
    providers = {
        "embedding": s.embedding_provider,
        "llm": s.llm_provider,
    }
    # Embedding status: which vector space is active, whether the model is
    # usable, and whether the stored index is compatible with it. Counts only
    # - no credentials, no file names, no document content.
    embeddings: dict = {"status": "unknown"}
    if db == "ok":
        try:
            from app.services.embedding_status import embedding_readiness

            session = get_session_factory()()
            try:
                snapshot = embedding_readiness(session)
            finally:
                session.close()
            embeddings = {
                "status": "ready" if snapshot["ready"] else "needs_attention",
                "provider": snapshot["identity"]["provider"],
                "model": snapshot["identity"]["model"],
                "dimensions": snapshot["identity"]["dimensions"],
                # The probe is unauthenticated: expose a provider/model/width
                # label and an opaque fingerprint, never the raw signature
                # (which carries the endpoint for OpenAI-compatible APIs).
                "label": snapshot["identity"]["label"],
                "fingerprint": snapshot["identity"]["fingerprint"],
                "model_available": snapshot["identity"]["model_available"],
                "model_detail": snapshot["identity"]["model_detail"],
                "documents_total": snapshot["corpus"]["documents_total"],
                "documents_stale": snapshot["corpus"]["documents_stale"],
                "documents_missing": snapshot["corpus"]["documents_missing"],
                "documents_needing_reindex": snapshot["corpus"]["documents_needing_reindex"],
                "reasons": snapshot["reasons"],
            }
        except Exception:  # noqa: BLE001 - readiness must never crash
            embeddings = {"status": "unknown", "detail": "embedding status unavailable"}
    # A readiness probe must fail when the database is unreachable; otherwise
    # Docker/Kubernetes keep routing traffic to a backend that cannot serve.
    return JSONResponse(
        status_code=200 if db == "ok" else 503,
        content={
            "status": "ready" if db == "ok" else "degraded",
            "database": db,
            "providers": providers,
            "embeddings": embeddings,
        },
    )


app.include_router(api_router, prefix="/api/v1")
