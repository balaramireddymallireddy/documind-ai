"""pgvector storage helpers with a controlled fallback to JSON embeddings.

Two representations coexist, on purpose:

* ``document_chunks.embedding_json`` (JSON) is the portable source of truth.
  SQLite, tests, and any PostgreSQL without the ``vector`` extension rank with
  it in Python exactly as before.
* ``document_chunks.embedding`` (``vector(n)``) is an additive PostgreSQL-only
  mirror, populated at ingestion when pgvector is available, and ranked in SQL
  with the ``<=>`` cosine-distance operator plus an HNSW index.

Nothing here is required for the SQLite path; every failure downgrades to the
JSON path instead of breaking retrieval. Capability is probed (and cached) per
engine so a database that gains the extension later is picked up without a
restart.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence

from sqlalchemy import text

from app.core.config import get_settings

logger = logging.getLogger("documind.vectors")

HNSW_INDEX_NAME = "ix_document_chunks_embedding_hnsw"
_CAPABILITY_TTL_SECONDS = 300
# engine URL -> (monotonic timestamp, available)
_capability_cache: dict[str, tuple[float, bool]] = {}
_warned: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    """Avoid a warning per request when a deployment asked for pgvector."""
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(message, *args)


def is_postgres(engine) -> bool:
    return getattr(engine.dialect, "name", "") == "postgresql"


def _engine_of(db_or_engine):
    if hasattr(db_or_engine, "get_bind"):
        return db_or_engine.get_bind().engine
    return db_or_engine


def _cache_key(engine) -> str:
    # str(url) renders the password as "***"; the key only needs identity.
    return str(engine.url)


def to_vector_literal(vec: Sequence[float]) -> str:
    """Render a Python vector as pgvector's text input format ('[1,2,3]')."""
    return "[" + ",".join(f"{float(v):.9g}" for v in vec) + "]"


def _probe(engine, dims: int | None = None) -> bool:
    """True when the extension exists and a compatible column is usable."""
    dims = int(dims or get_settings().embedding_dimensions)
    sql = text(
        """
        SELECT
          EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')
          AND EXISTS (
            SELECT 1 FROM pg_attribute
            WHERE attrelid = 'document_chunks'::regclass
              AND attname = 'embedding'
              AND NOT attisdropped
              AND format_type(atttypid, atttypmod) = :expected_type
          )
        """
    )
    try:
        with engine.connect() as conn:
            return bool(conn.execute(sql, {"expected_type": f"vector({dims})"}).scalar())
    except Exception:  # noqa: BLE001 - missing table/permissions -> use JSON
        return False


def pgvector_available(db_or_engine, refresh: bool = False) -> bool:
    """Cheap, cached check for a usable pgvector column on this database."""
    engine = _engine_of(db_or_engine)
    if not is_postgres(engine):
        return False
    key = _cache_key(engine)
    cached = _capability_cache.get(key)
    now = time.monotonic()
    if not refresh and cached and now - cached[0] < _CAPABILITY_TTL_SECONDS:
        return cached[1]
    ok = _probe(engine)
    _capability_cache[key] = (now, ok)
    return ok


def mark_unavailable(db_or_session) -> None:
    """Disable the SQL path for this engine after a runtime query failure."""
    _capability_cache[_cache_key(_engine_of(db_or_session))] = (time.monotonic(), False)


def ensure_pgvector_schema(engine, dims: int | None = None) -> bool:
    """Create/upgrade the additive pgvector schema. Never raises.

    Idempotent: safe to call at startup (development) or from a migration.
    Returns False when pgvector cannot be used, in which case retrieval keeps
    working through the JSON path.
    """
    if not is_postgres(engine):
        return False
    s = get_settings()
    dims = int(dims or s.embedding_dimensions)
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(
                text(
                    f"ALTER TABLE document_chunks "
                    f"ADD COLUMN IF NOT EXISTS embedding vector({dims})"
                )
            )
            # HNSW needs no training data and is safe to build on a live table.
            conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {HNSW_INDEX_NAME} "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
        _capability_cache[_cache_key(engine)] = (time.monotonic(), True)
        logger.info("pgvector ready (vector(%s), %s)", dims, HNSW_INDEX_NAME)
        return True
    except Exception as exc:  # noqa: BLE001 - fallback is the documented path
        _capability_cache[_cache_key(engine)] = (time.monotonic(), False)
        logger.warning(
            "pgvector unavailable (%s); retrieval will use JSON embeddings in Python",
            type(exc).__name__,
        )
        return False


def active_backend(db_or_session, backend: str | None = None) -> str:
    """Resolve the effective backend: "pgvector" or "json"."""
    mode = (backend or get_settings().vector_backend or "auto").lower()
    if mode == "json":
        return "json"
    engine = _engine_of(db_or_session)
    if not is_postgres(engine):
        return "json"
    if pgvector_available(engine):
        return "pgvector"
    if mode == "pgvector":
        _warn_once(
            f"requested-pgvector:{_cache_key(engine)}",
            "VECTOR_BACKEND=pgvector but the vector extension/column is missing; "
            "falling back to JSON embeddings",
        )
    return "json"


def write_embeddings(db, rows: Sequence[tuple[str, Sequence[float]]]) -> int:
    """Mirror ingestion embeddings into the pgvector column.

    ``rows`` is [(chunk_id, vector)]. A no-op on SQLite or when pgvector is
    unavailable; the JSON column is always the durable representation.
    """
    if not rows or active_backend(db) != "pgvector":
        return 0
    payload = [{"id": cid, "v": to_vector_literal(vec)} for cid, vec in rows]
    try:
        # Savepoint: a mirror failure must not abort the caller's chunk insert
        # (a failed statement poisons the surrounding transaction on Postgres).
        with db.begin_nested():
            db.execute(
                text("UPDATE document_chunks SET embedding = CAST(:v AS vector) WHERE id = :id"),
                payload,
            )
    except Exception as exc:  # noqa: BLE001
        _capability_cache[_cache_key(_engine_of(db))] = (time.monotonic(), False)
        logger.warning(
            "Could not mirror embeddings into pgvector (%s); JSON embeddings stay authoritative",
            type(exc).__name__,
        )
        return 0
    return len(payload)


def scrub_score(value) -> float:
    """Cosine similarity from a pgvector expression, NaN-safe."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(score) or math.isinf(score) else score
