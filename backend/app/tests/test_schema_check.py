"""Contract tests for ``app.services.schema_check``.

Everything here runs against disposable SQLite databases that this file creates
itself (in-memory, or a ``tmp_path`` file). No test touches the development
database, the docstore, a network service or a downloaded model.
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, exc, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.session import Base
from app.models import models  # noqa: F401  (registers every table on Base.metadata)
from app.services.schema_check import (
    IDENTITY_COLUMNS,
    migration_required_message,
    missing_embedding_identity_columns,
)

DOCS_COLUMN = "documents.embedding_model"
CHUNKS_COLUMN = "document_chunks.embedding_model"


def _memory_engine():
    """A private in-memory database; StaticPool keeps one shared connection."""
    return create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )


def _full_schema_engine():
    """The real ORM schema, created in a disposable in-memory database."""
    engine = _memory_engine()
    Base.metadata.create_all(engine)
    return engine


def _minimal_engine(
    *,
    documents_table: bool = True,
    chunks_table: bool = True,
    documents_column: bool = True,
    chunks_column: bool = True,
):
    """Two tables with independently controllable presence of the identity column."""
    engine = _memory_engine()
    with engine.begin() as conn:
        if documents_table:
            column = ", embedding_model TEXT" if documents_column else ""
            conn.execute(text(f"CREATE TABLE documents (id TEXT PRIMARY KEY{column})"))
        if chunks_table:
            column = ", embedding_model TEXT" if chunks_column else ""
            conn.execute(text(f"CREATE TABLE document_chunks (id TEXT PRIMARY KEY{column})"))
    return engine


# --------------------------------------------------------------- the happy path
def test_engine_input_with_full_schema_returns_empty_list():
    engine = _full_schema_engine()
    assert missing_embedding_identity_columns(engine) == []


def test_connection_input_with_full_schema_returns_empty_list():
    engine = _full_schema_engine()
    with engine.connect() as conn:
        assert missing_embedding_identity_columns(conn) == []


def test_session_bind_returns_the_same_result():
    """Callers pass ``Session.get_bind()``; both flavours must agree."""
    engine = _full_schema_engine()
    session = Session(bind=engine)
    try:
        assert missing_embedding_identity_columns(session.get_bind()) == []
    finally:
        session.close()


# ------------------------------------------------------------- missing columns
def test_missing_documents_column_is_reported_by_exact_name():
    engine = _minimal_engine(documents_column=False)
    assert missing_embedding_identity_columns(engine) == [DOCS_COLUMN]


def test_missing_chunks_column_is_reported_by_exact_name():
    engine = _minimal_engine(chunks_column=False)
    assert missing_embedding_identity_columns(engine) == [CHUNKS_COLUMN]


def test_both_columns_missing_are_reported_in_declared_order():
    engine = _minimal_engine(documents_column=False, chunks_column=False)
    expected = [DOCS_COLUMN, CHUNKS_COLUMN]
    first = missing_embedding_identity_columns(engine)
    second = missing_embedding_identity_columns(engine)
    assert first == expected
    assert second == expected, "the result must be deterministic"
    assert [f"{t}.{c}" for t, c in IDENTITY_COLUMNS] == expected


# --------------------------------------------------------------- missing tables
def test_absent_table_reports_its_required_column():
    engine = _minimal_engine(chunks_table=False)
    assert missing_embedding_identity_columns(engine) == [CHUNKS_COLUMN]


def test_empty_database_reports_both_required_columns_without_raising():
    engine = _memory_engine()
    assert missing_embedding_identity_columns(engine) == [DOCS_COLUMN, CHUNKS_COLUMN]


# ------------------------------------------------------------------- JSON shape
def test_result_is_json_serialisable_and_round_trips():
    engine = _minimal_engine(documents_column=False, chunks_column=False)
    payload = json.dumps({"missing": missing_embedding_identity_columns(engine)})
    assert json.loads(payload) == {"missing": [DOCS_COLUMN, CHUNKS_COLUMN]}


# ------------------------------------------------------------ error propagation
def test_inspection_errors_propagate_instead_of_looking_healthy(tmp_path):
    """An unreachable database must not be reported as a ready schema."""
    broken = create_engine(f"sqlite:///{tmp_path / 'absent-dir' / 'db.sqlite'}")
    with pytest.raises(exc.SQLAlchemyError):
        missing_embedding_identity_columns(broken)


# ------------------------------------------------------------------ the message
def test_migration_message_names_every_missing_entry():
    missing = [DOCS_COLUMN, CHUNKS_COLUMN]
    message = migration_required_message(missing)
    assert isinstance(message, str) and message
    for entry in missing:
        assert entry in message
    assert "0004_embedding_identity" in message
    assert "alembic upgrade head" in message


def test_migration_message_records_the_create_all_caveat():
    message = migration_required_message([DOCS_COLUMN])
    assert "0003_chunk_similarity" in message
    assert "alembic_version" in message
    # Advice only: no shell execution is implied or performed here.
    assert "copy of the database" in message


def test_migration_message_stays_a_string_when_nothing_is_missing():
    message = migration_required_message([])
    assert isinstance(message, str) and message
    assert "embedding-identity" in message
