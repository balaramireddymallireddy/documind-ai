"""record the embedding vector space per document and chunk

Revision ID: 0004_embedding_identity
Revises: 0003_chunk_similarity
Create Date: 2026-10-20

Switching embedding providers changes the vector space. Comparing vectors from
two different models is meaningless, so every chunk and document now records
the signature that produced it (``provider:model:dimensions``) and retrieval
only considers chunks in the configured signature.

Existing rows keep ``NULL`` on purpose:

* no vector is rewritten, re-embedded, or deleted by this migration;
* the application treats ``NULL`` as the legacy mock hash vector space, which
  is the only embedder this deployment used before signatures existed;
* under a real provider, ``NULL`` rows are reported as needing a re-index and
  are never compared with the new query vectors.

Re-indexing is an explicit, non-destructive operation: the original uploaded
files, document metadata, users, conversations and permissions are untouched;
``POST /documents/{id}/reprocess`` rebuilds only that document's chunks.

This migration is additive and safe on SQLite and PostgreSQL. It does not
touch the pgvector column or its dimension: a dimension change requires a
deliberate index rebuild (the application falls back to JSON cosine ranking
until then rather than writing vectors into an incompatible column).
"""
import sqlalchemy as sa

from alembic import op

revision = "0004_embedding_identity"
down_revision = "0003_chunk_similarity"
branch_labels = None
depends_on = None

_TABLES = ("documents", "document_chunks")
_COLUMN = "embedding_model"


def _has_column(bind, table: str, column: str) -> bool:
    inspector = sa.inspect(bind)
    if table not in inspector.get_table_names():
        return False
    return column in {c["name"] for c in inspector.get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    for table in _TABLES:
        # checkfirst: a development database created by ``create_all`` may
        # already have the column when Alembic is later stamped/upgraded.
        if not _has_column(bind, table, _COLUMN):
            op.add_column(table, sa.Column(_COLUMN, sa.String(length=200), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    for table in _TABLES:
        if _has_column(bind, table, _COLUMN):
            with op.batch_alter_table(table) as batch:
                batch.drop_column(_COLUMN)
