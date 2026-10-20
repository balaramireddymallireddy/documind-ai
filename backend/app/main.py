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
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.session import Base, get_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    s = get_settings()
    storage = Path(s.storage_dir)
    (storage / "docstore").mkdir(parents=True, exist_ok=True)
    engine = get_engine()
    from importlib import import_module as _im
    _im("app.models.models")  # register tables

    # Simple create_all bootstrap for dev/test; production uses Alembic migrations.
    Base.metadata.create_all(engine)
    _ensure_pgvector(engine)
    app.state.settings = s
    yield


def _ensure_pgvector(engine) -> None:
    if not engine.url.get_driver_name().startswith("postgresql"):
        return
    try:
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
    except Exception:
        pass


settings = get_settings()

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
    from app.db.session import get_engine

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
    return {"status": "ready" if db == "ok" else "degraded", "database": db, "providers": providers}


app.include_router(api_router, prefix="/api/v1")
