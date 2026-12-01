"""pgvector embeddings for document chunks

Revision ID: 0002_pgvector
Revises: 0001_initial
Create Date: 2026-10-20

Adds the PostgreSQL-only vector mirror used for SQL similarity ranking:

* ``document_chunks.embedding vector(N)`` (N = ``EMBEDDING_DIMENSIONS``)
* ``ix_document_chunks_embedding_hnsw`` (HNSW, cosine ops)

The JSON column remains the portable source of truth, so this migration is
optional: if the ``vector`` extension cannot be created (plain PostgreSQL
without pgvector, or a role that may not install extensions) it logs a warning,
leaves the schema untouched, and the application keeps retrieving through the
JSON path. SQLite is a no-op.
"""
import logging

from alembic import op
from app.core.config import get_settings

revision = "0002_pgvector"
down_revision = "0001_initial"
branch_labels = None
depends_on = None

INDEX_NAME = "ix_document_chunks_embedding_hnsw"
logger = logging.getLogger("alembic.runtime.migration")


def upgrade() -> None:
    if op.get_context().dialect.name != "postgresql":
        return
    dims = int(get_settings().embedding_dimensions)
    try:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except Exception as exc:  # noqa: BLE001 - documented JSON fallback
        logger.warning(
            "pgvector extension unavailable (%s); leaving embeddings in JSON. "
            "Install pgvector (or use the pgvector/pgvector image) and rerun "
            "`alembic upgrade head` to enable SQL vector ranking.",
            type(exc).__name__,
        )
        return
    op.execute(
        f"ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS embedding vector({dims})"
    )
    op.execute(
        f"CREATE INDEX IF NOT EXISTS {INDEX_NAME} "
        "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
    )
    # Backfill rows written before the column existed. Chunks ingested after
    # this migration are populated directly by the ingestion pipeline.
    op.execute(
        "UPDATE document_chunks SET embedding = CAST(embedding_json AS text)::vector "
        "WHERE embedding IS NULL AND embedding_json IS NOT NULL"
    )


def downgrade() -> None:
    if op.get_context().dialect.name != "postgresql":
        return
    op.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
    op.execute("ALTER TABLE document_chunks DROP COLUMN IF EXISTS embedding")
    # The extension is shared with other schemas/tables and is left in place.
