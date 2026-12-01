"""Document listing on a database that predates migration 0004.

``GET /api/v1/documents`` must keep working when the schema has no
``documents.embedding_model`` column, no ``document_chunks.embedding_model``
column, or no ``document_chunks`` table at all. The status service and the
readiness probe already describe those schemas; the list must not turn the gap
into a 500, and it must not turn it into a misleading empty page either. A
database whose ``documents`` table itself is gone is not a legacy schema, so the
failure has to stay visible.

Every test here builds its own disposable SQLite file and seeds rows with Core
INSERTs that name only the columns the variant actually has. Nothing touches the
live database or the shared test database.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from app.api.v1.documents import list_documents
from app.db.session import Base
from app.models.models import Document, DocumentChunk

SIGNATURE = "mock:mock-embed-1:256"
FOREIGN_SIGNATURE = "sentence_transformers:sentence-transformers/all-MiniLM-L6-v2:384"

DROP_DOCUMENT_SIGNATURE = "ALTER TABLE documents DROP COLUMN embedding_model"
DROP_CHUNK_SIGNATURE = "ALTER TABLE document_chunks DROP COLUMN embedding_model"
DROP_CHUNK_TABLE = "DROP TABLE document_chunks"

#: variant -> (statements that make it a legacy schema, docs column?, chunks column?)
VARIANTS = {
    "complete": ((), True, True),
    "no-document-signature": ((DROP_DOCUMENT_SIGNATURE,), False, True),
    "no-chunk-signature": ((DROP_CHUNK_SIGNATURE,), True, False),
    "no-chunk-table": ((DROP_CHUNK_TABLE,), True, False),
    "no-signatures": ((DROP_DOCUMENT_SIGNATURE, DROP_CHUNK_SIGNATURE), False, False),
}

pytestmark = pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 35, 0),
    reason="SQLite cannot DROP COLUMN before 3.35; no legacy variant can be built",
)

OWNER = "owner-1"


@contextmanager
def _schema(tmp_path, variant):
    drops, has_document_column, has_chunk_column = VARIANTS[variant]
    engine = create_engine(f"sqlite:///{tmp_path / f'{variant}.db'}")
    Base.metadata.create_all(engine)
    for statement in drops:
        with engine.begin() as conn:
            conn.execute(text(statement))
    try:
        yield engine, has_document_column, has_chunk_column
    finally:
        engine.dispose()


def _seed(engine, *, has_document_column: bool, has_chunk_column: bool, corpus=None):
    """Four documents covering every state the list can report."""
    corpus = corpus or [
        # (id, status, chunk_count, stored signature, chunks in the table)
        ("doc-current", "indexed", 2, SIGNATURE, 2),
        ("doc-missing", "indexed", 0, SIGNATURE, 0),
        ("doc-reindexing", "processing", 1, SIGNATURE, 1),
        ("doc-pending", "uploaded", 0, "", 0),
    ]
    base = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
    with engine.begin() as conn:
        for index, (doc_id, status, chunk_count, signature, _chunks) in enumerate(corpus):
            created = base + timedelta(seconds=index)
            values = {
                "id": doc_id,
                "owner_id": OWNER,
                "original_filename": f"{doc_id}.md",
                "stored_filename": f"{doc_id}.stored",
                "content_type": "text/markdown",
                "file_ext": "md",
                "file_size": 12,
                "sha256": "0" * 64,
                "page_count": 1,
                "status": status,
                "error_message": "",
                "chunk_count": chunk_count,
                "created_at": created,
                "updated_at": created,
            }
            if has_document_column:
                values["embedding_model"] = signature
            conn.execute(Document.__table__.insert(), values)
        chunk_rows = []
        for doc_id, _status, _count, signature, chunks in corpus:
            for n in range(chunks):
                row = {
                    "id": f"{doc_id}-c{n}",
                    "document_id": doc_id,
                    "owner_id": OWNER,
                    "chunk_index": n,
                    "text": f"{doc_id} chunk {n}",
                    "page_number": 1,
                    "section": "",
                    "embedding_json": [0.1, 0.2, 0.3],
                    "similarity": 0.0,
                    "token_estimate": 3,
                    "created_at": base,
                }
                if has_chunk_column:
                    row["embedding_model"] = signature
                chunk_rows.append(row)
        # The "no-chunk-table" variant has no table to insert into; the chunk
        # rows only exist to prove that an eager load cannot reach them.
        if chunk_rows and "document_chunks" in set(inspect(engine).get_table_names()):
            conn.execute(DocumentChunk.__table__.insert(), chunk_rows)


def _list(engine, **kwargs):
    params = {
        "q": None,
        "status": None,
        "index_state": None,
        "collection_id": None,
        "limit": 50,
        "offset": 0,
    }
    params.update(kwargs)
    with Session(engine) as db:
        return list_documents(db=db, user=SimpleNamespace(id=OWNER), **params)


def _ids(page) -> list[str]:
    return [item.id for item in page.items]


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_listing_returns_every_document_on_legacy_schemas(tmp_path, variant):
    """Unfiltered listing works and reports the natural per-row state."""
    with _schema(tmp_path, variant) as (engine, has_doc_col, has_chunk_col):
        _seed(engine, has_document_column=has_doc_col, has_chunk_column=has_chunk_col)
        page = _list(engine)
    assert page.total == 4
    assert set(_ids(page)) == {"doc-current", "doc-missing", "doc-reindexing", "doc-pending"}
    assert {item.id: item.index_state for item in page.items} == {
        "doc-current": "current",
        "doc-missing": "missing",
        "doc-reindexing": "reindexing",
        "doc-pending": "pending",
    }


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize(
    "index_state,expected",
    [
        ("current", ["doc-current"]),
        ("stale", []),
        ("missing", ["doc-missing"]),
        ("reindexing", ["doc-reindexing"]),
    ],
)
def test_index_state_filter_agrees_with_the_row_label(tmp_path, variant, index_state, expected):
    """A filter never lists a document under a state the row itself denies.

    Under the mock provider unversioned legacy rows belong to the active space,
    so an indexed row with vectors is ``current`` and nothing is ``stale`` -
    whether or not the signature columns exist.
    """
    with _schema(tmp_path, variant) as (engine, has_doc_col, has_chunk_col):
        _seed(engine, has_document_column=has_doc_col, has_chunk_column=has_chunk_col)
        page = _list(engine, index_state=index_state)
    assert _ids(page) == expected
    assert page.total == len(expected)
    assert all(item.index_state == index_state for item in page.items)


def test_unversioned_rows_are_stale_under_a_real_provider(tmp_path, monkeypatch):
    """Without the signature column the vector space cannot be verified.

    Under any provider other than mock the only honest answer is "stale" for
    indexed rows that have vectors, and "current" for none of them - the same
    verdict ``index_state()`` gives the individual rows.
    """
    from app.ingestion import reindex

    monkeypatch.setattr(reindex, "legacy_null_identity_compatible", lambda: False)
    with _schema(tmp_path, "no-document-signature") as (engine, has_doc_col, has_chunk_col):
        _seed(engine, has_document_column=has_doc_col, has_chunk_column=has_chunk_col)
        assert _ids(_list(engine, index_state="stale")) == ["doc-current"]
        assert _ids(_list(engine, index_state="current")) == []
        assert _ids(_list(engine, index_state="missing")) == ["doc-missing"]
        page = _list(engine, index_state="stale")
    assert [item.index_state for item in page.items] == ["stale"]


def test_complete_schema_still_separates_a_foreign_vector_space(tmp_path):
    """The unchanged branch keeps its meaning: another signature is stale."""
    with _schema(tmp_path, "complete") as (engine, has_doc_col, has_chunk_col):
        _seed(
            engine,
            has_document_column=has_doc_col,
            has_chunk_column=has_chunk_col,
            corpus=[("doc-foreign", "indexed", 1, FOREIGN_SIGNATURE, 1)],
        )
        assert _ids(_list(engine, index_state="stale")) == ["doc-foreign"]
        assert _ids(_list(engine, index_state="current")) == []


def test_pagination_and_total_without_the_signature_column(tmp_path):
    """Totals and slicing come from the rows, not from an empty fallback."""
    corpus = [(f"doc-{n}", "indexed", 1, SIGNATURE, 1) for n in range(1, 6)]
    with _schema(tmp_path, "no-document-signature") as (engine, has_doc_col, has_chunk_col):
        _seed(
            engine,
            has_document_column=has_doc_col,
            has_chunk_column=has_chunk_col,
            corpus=corpus,
        )
        page = _list(engine, limit=2, offset=1)
        first = _list(engine, limit=100, offset=0)
    # created_at increases with the index, so newest first: doc-5 ... doc-1.
    assert page.total == 5
    assert _ids(page) == ["doc-4", "doc-3"]
    assert _ids(first) == ["doc-5", "doc-4", "doc-3", "doc-2", "doc-1"]
    assert all(item.index_state == "current" for item in page.items)


def test_missing_documents_table_is_an_error_not_an_empty_list(tmp_path):
    """A broken schema must surface, not be reported as an empty corpus."""
    from fastapi.testclient import TestClient

    from app.api.deps import require_auth
    from app.db.session import get_db
    from app.main import app

    with _schema(tmp_path, "complete") as (engine, _doc_col, _chunk_col):
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE documents"))

        def _session():
            db = Session(engine)
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _session
        app.dependency_overrides[require_auth] = lambda: SimpleNamespace(id=OWNER)
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.get("/api/v1/documents")
        finally:
            app.dependency_overrides.pop(get_db, None)
            app.dependency_overrides.pop(require_auth, None)

    assert response.status_code == 500
    assert "items" not in response.json()
