"""initial schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-10-19
"""
from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("email", sa.String(320), nullable=False, unique=True, index=True),
        sa.Column("password_hash", sa.String(200), nullable=False),
        sa.Column("display_name", sa.String(120)),
        sa.Column("is_active", sa.Boolean),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "collections",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("owner_id", sa.String(32), sa.ForeignKey("users.id", ondelete="CASCADE"), index=True),
        sa.Column("name", sa.String(150), nullable=False),
        sa.Column("description", sa.String(500)),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "documents",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("owner_id", sa.String(32), sa.ForeignKey("users.id", ondelete="CASCADE"), index=True),
        sa.Column("original_filename", sa.String(255), nullable=False),
        sa.Column("stored_filename", sa.String(255), nullable=False, unique=True),
        sa.Column("content_type", sa.String(150)),
        sa.Column("file_ext", sa.String(10), nullable=False),
        sa.Column("file_size", sa.Integer),
        sa.Column("sha256", sa.String(64)),
        sa.Column("page_count", sa.Integer, nullable=True),
        sa.Column("status", sa.String(20), index=True),
        sa.Column("error_message", sa.Text),
        sa.Column("chunk_count", sa.Integer),
        sa.Column("created_at", sa.DateTime(timezone=True), index=True),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "document_collections",
        sa.Column("document_id", sa.String(32), sa.ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("collection_id", sa.String(32), sa.ForeignKey("collections.id", ondelete="CASCADE"), primary_key=True),
        sa.UniqueConstraint("document_id", "collection_id"),
    )
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("document_id", sa.String(32), sa.ForeignKey("documents.id", ondelete="CASCADE"), index=True),
        sa.Column("owner_id", sa.String(32), index=True),
        sa.Column("chunk_index", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("page_number", sa.Integer, nullable=True),
        sa.Column("section", sa.String(200)),
        sa.Column("vector", sa.types.NullType, nullable=True) if False else sa.Column("embedding_json", sa.JSON),
        sa.Column("similarity_monitor", sa.Float, nullable=True, comment="reserved"),
        sa.Column("token_estimate", sa.Integer),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_chunk_doc_index"),
    )
    op.create_table(
        "conversations",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("owner_id", sa.String(32), sa.ForeignKey("users.id", ondelete="CASCADE"), index=True),
        sa.Column("title", sa.String(200)),
        sa.Column("collection_id", sa.String(32), sa.ForeignKey("collections.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "messages",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("conversation_id", sa.String(32), sa.ForeignKey("conversations.id", ondelete="CASCADE"), index=True),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("citations_json", sa.JSON),
        sa.Column("retrieval_meta_json", sa.JSON),
        sa.Column("evidence_sufficient", sa.Boolean),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("document_id", sa.String(32), sa.ForeignKey("documents.id", ondelete="CASCADE"), index=True),
        sa.Column("attempt", sa.Integer),
        sa.Column("status", sa.String(20)),
        sa.Column("error_message", sa.Text),
        sa.Column("duration_ms", sa.Integer),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "evaluation_dataset_cases",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("dataset_id", sa.String(32), index=True),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("expected_facts", sa.JSON),
        sa.Column("relevant_chunk_ids", sa.JSON),
        sa.Column("answerable", sa.Boolean),
    )
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("owner_id", sa.String(32), index=True),
        sa.Column("dataset_id", sa.String(32)),
        sa.Column("embedder", sa.String(100)),
        sa.Column("retriever_mode", sa.String(30)),
        sa.Column("cases_total", sa.Integer),
        sa.Column("results", sa.JSON),
        sa.Column("latency_ms_avg", sa.Float),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "audit_events",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("user_id", sa.String(32), index=True),
        sa.Column("event", sa.String(60), nullable=False),
        sa.Column("detail", sa.String(300)),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )


def downgrade() -> None:
    for t in ("audit_events", "evaluation_runs", "evaluation_dataset_cases", "ingestion_jobs",
              "messages", "conversations", "document_chunks", "document_collections",
              "documents", "collections", "users"):
        op.drop_table(t)
