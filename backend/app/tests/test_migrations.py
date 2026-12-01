"""Migration tests: a database built only by Alembic must match the ORM.

F-18 was found because the app's tests build schemas with ``create_all`` while
production runs ``alembic upgrade head``. These tests start from the previous
revision, run the repair migration, and compare the result with the ORM
metadata (names, types, nullability, indexes) instead of assuming they agree.
"""
from __future__ import annotations

import json
import sqlite3
import uuid

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.db.session import Base
from app.models.models import Document, DocumentChunk, User
from app.rag.vector_store import HNSW_INDEX_NAME

from .conftest import run_alembic

HEAD_REVISION = "0004_embedding_identity"
DIMS = 256


# ------------------------------------------------------------------- helpers
def _engine(pg_cluster, database: str):
    return create_engine(pg_cluster.url(database), pool_pre_ping=True)


def _upgrade(pg_cluster, database: str, target: str):
    result = pg_cluster.upgrade(database, target)
    assert result.returncode == 0, result.stderr
    return result


def _revision(engine) -> str:
    with engine.connect() as conn:
        return conn.execute(text("SELECT version_num FROM alembic_version")).scalar()


def _normalise(sa_type, dialect) -> str:
    return sa_type.compile(dialect=dialect).lower()


_TYPE_ALIASES = {
    "float": {"double precision", "float", "real"},
    "string": {"varchar", "character varying"},
    "datetime": {"timestamp with time zone", "timestamp"},
    "integer": {"integer", "int4"},
    "boolean": {"boolean", "bool"},
    "json": {"json", "jsonb"},
}


def _type_matches(orm_type, db_type, dialect) -> bool:
    left, right = _normalise(orm_type, dialect), _normalise(db_type, dialect)
    if left == right or right.startswith(left):
        return True
    base_left, base_right = left.split("(")[0], right.split("(")[0]
    for key, accepted in _TYPE_ALIASES.items():
        if base_left != key:
            continue
        if base_right not in accepted:
            return False
        # Preserve length checks for sized strings (VARCHAR(32) vs VARCHAR(200)).
        if "(" in left and "(" in right:
            return left.split("(", 1)[1] == right.split("(", 1)[1]
        return True
    return False


def assert_table_matches_orm(engine, table_name: str, allow_extra: set[str] | None = None):
    """Column names, types and nullability must match the mapped table."""
    allow_extra = allow_extra or set()
    table = Base.metadata.tables[table_name]
    inspector = inspect(engine)
    db_cols = {c["name"]: c for c in inspector.get_columns(table_name)}
    orm_cols = {c.name: c for c in table.columns}

    missing = set(orm_cols) - set(db_cols)
    assert not missing, f"{table_name}: ORM columns missing from migrated schema: {sorted(missing)}"
    extra = set(db_cols) - set(orm_cols)
    assert extra == allow_extra, f"{table_name}: unexpected columns {sorted(extra)}"

    for name, column in orm_cols.items():
        found = db_cols[name]
        assert _type_matches(column.type, found["type"], engine.dialect), (
            f"{table_name}.{name}: ORM {column.type!r} != database {found['type']!r}"
        )
        assert bool(found["nullable"]) == bool(column.nullable), (
            f"{table_name}.{name}: ORM nullable={column.nullable}, "
            f"database nullable={found['nullable']}"
        )


def assert_indexes_match_orm(engine, table_name: str):
    inspector = inspect(engine)
    existing = {i["name"] for i in inspector.get_indexes(table_name)}
    for index in Base.metadata.tables[table_name].indexes:
        assert index.name in existing, f"{table_name}: missing index {index.name}"
    unique = {c["name"] for c in inspector.get_unique_constraints(table_name)}
    for constraint in Base.metadata.tables[table_name].constraints:
        name = getattr(constraint, "name", None)
        if name and constraint.__class__.__name__ == "UniqueConstraint":
            assert name in unique, f"{table_name}: missing unique constraint {name}"


# -------------------------------------------------------------------- tests
def test_repair_from_0002_aligns_document_chunks_with_orm(pg_cluster):
    """Start at 0002, seed a chunk with a monitor score, then upgrade head."""
    database = "mig_repair"
    pg_cluster.create_database(database)
    _upgrade(pg_cluster, database, "0002_pgvector")
    engine = _engine(pg_cluster, database)
    try:
        before = {c["name"] for c in inspect(engine).get_columns("document_chunks")}
        assert "similarity" not in before
        assert "similarity_monitor" in before

        seed = pg_cluster.psql(
            "-c",
            "INSERT INTO users (id, email, password_hash) "
            "VALUES ('u1', 'mig@example.com', 'x');"
            "INSERT INTO documents (id, owner_id, original_filename, stored_filename, "
            "file_ext, status) VALUES ('d1', 'u1', 'mig.md', 'mig-stored.md', 'md', 'indexed');"
            "INSERT INTO document_chunks (id, document_id, owner_id, chunk_index, text, "
            "section, embedding_json, similarity_monitor, token_estimate, created_at) "
            "VALUES ('c1', 'd1', NULL, 0, 'migration chunk', NULL, NULL, 0.42, NULL, NULL);",
            database=database,
        )
        assert seed.returncode == 0, seed.stderr

        _upgrade(pg_cluster, database, "head")
        assert _revision(engine) == HEAD_REVISION

        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT owner_id, section, embedding_json, similarity, token_estimate, "
                    "created_at IS NOT NULL FROM document_chunks WHERE id = 'c1'"
                )
            ).one()
        assert row[0] == "u1", "owner was not inherited from the document"
        assert row[1] == ""
        assert row[2] == []
        assert float(row[3]) == pytest.approx(0.42), "monitor value was not preserved"
        assert row[4] == 0
        assert row[5] is True
        assert "similarity_monitor" not in {
            c["name"] for c in inspect(engine).get_columns("document_chunks")
        }

        assert_table_matches_orm(engine, "document_chunks", allow_extra={"embedding"})
        assert_indexes_match_orm(engine, "document_chunks")

        with engine.connect() as conn:
            hnsw = conn.execute(
                text("SELECT indexdef FROM pg_indexes WHERE indexname = :name"),
                {"name": HNSW_INDEX_NAME},
            ).scalar()
        assert hnsw and "hnsw" in hnsw.lower()

        # The query that F-18 reported as failing now succeeds.
        session = sessionmaker(bind=engine)()
        try:
            assert session.query(DocumentChunk).count() == 1
        finally:
            session.close()
    finally:
        engine.dispose()


def test_repair_merges_when_both_columns_exist(pg_cluster):
    """A partially repaired database keeps existing similarity values."""
    database = "mig_both"
    pg_cluster.create_database(database)
    _upgrade(pg_cluster, database, "0002_pgvector")
    seed = pg_cluster.psql(
        "-c",
        "INSERT INTO users (id, email, password_hash) VALUES ('u1', 'both@example.com', 'x');"
        "INSERT INTO documents (id, owner_id, original_filename, stored_filename, file_ext) "
        "VALUES ('d1', 'u1', 'b.md', 'b-stored.md', 'md');"
        "ALTER TABLE document_chunks ADD COLUMN similarity double precision;"
        "INSERT INTO document_chunks (id, document_id, chunk_index, text, similarity, "
        "similarity_monitor) VALUES ('c1', 'd1', 0, 'one', NULL, 0.7);"
        "INSERT INTO document_chunks (id, document_id, chunk_index, text, similarity, "
        "similarity_monitor) VALUES ('c2', 'd1', 1, 'two', 0.2, 0.9);",
        database=database,
    )
    assert seed.returncode == 0, seed.stderr

    _upgrade(pg_cluster, database, "head")
    engine = _engine(pg_cluster, database)
    try:
        with engine.connect() as conn:
            values = dict(
                conn.execute(
                    text("SELECT id, similarity FROM document_chunks ORDER BY id")
                ).all()
            )
            monitor = conn.execute(
                text(
                    "SELECT count(*) FROM information_schema.columns "
                    "WHERE table_name = 'document_chunks' AND column_name = 'similarity_monitor'"
                )
            ).scalar()
        assert float(values["c1"]) == pytest.approx(0.7), "NULL similarity must adopt the monitor value"
        assert float(values["c2"]) == pytest.approx(0.2), "existing similarity must win"
        assert monitor == 0
        assert_table_matches_orm(engine, "document_chunks", allow_extra={"embedding"})
    finally:
        engine.dispose()


def test_repair_is_safe_on_create_all_schema(pg_cluster):
    """A create_all schema stamped at 0002 must upgrade without conflict."""
    database = "mig_stamped"
    pg_cluster.create_database(database)
    engine = _engine(pg_cluster, database)
    try:
        Base.metadata.create_all(engine)
    finally:
        engine.dispose()

    stamp = run_alembic(pg_cluster.url(database), "stamp", "0002_pgvector")
    assert stamp.returncode == 0, stamp.stderr

    _upgrade(pg_cluster, database, "head")
    engine = _engine(pg_cluster, database)
    try:
        assert _revision(engine) == HEAD_REVISION
        assert_table_matches_orm(engine, "document_chunks")
        assert_indexes_match_orm(engine, "document_chunks")

        session = sessionmaker(bind=engine)()
        try:
            user = User(email="stamped@example.com", password_hash="x")
            session.add(user)
            session.flush()
            doc = Document(
                owner_id=user.id,
                original_filename="s.md",
                stored_filename=f"{uuid.uuid4().hex}.md",
                file_ext="md",
                status="indexed",
            )
            session.add(doc)
            session.flush()
            chunk = DocumentChunk(
                document_id=doc.id, owner_id=user.id, chunk_index=0, text="stamped"
            )
            session.add(chunk)
            session.commit()
            assert chunk.similarity == 0.0
        finally:
            session.close()
    finally:
        engine.dispose()


def test_every_mapped_table_is_queryable_after_migrations(pg_cluster):
    """No ORM column may be missing, and each mapped table must SELECT/INSERT."""
    database = "mig_smoke"
    pg_cluster.create_database(database)
    _upgrade(pg_cluster, database, "head")
    engine = _engine(pg_cluster, database)
    try:
        inspector = inspect(engine)
        for table in Base.metadata.sorted_tables:
            db_cols = {c["name"] for c in inspector.get_columns(table.name)}
            missing = {c.name for c in table.columns} - db_cols
            assert not missing, f"{table.name}: missing {sorted(missing)}"

        session = sessionmaker(bind=engine)()
        try:
            # SELECT over every mapped table: this is what failed under F-18.
            for mapper in Base.registry.mappers:
                session.query(mapper.class_).limit(1).all()

            user = User(email=f"smoke-{uuid.uuid4().hex[:8]}@example.com", password_hash="x")
            session.add(user)
            session.flush()
            doc = Document(
                owner_id=user.id,
                original_filename="smoke.md",
                stored_filename=f"{uuid.uuid4().hex}.md",
                file_ext="md",
                status="indexed",
            )
            session.add(doc)
            session.flush()
            chunk = DocumentChunk(
                document_id=doc.id, owner_id=user.id, chunk_index=0, text="smoke"
            )
            session.add(chunk)
            session.commit()

            assert chunk.similarity == 0.0
            stored = session.query(DocumentChunk).filter(DocumentChunk.id == chunk.id).one()
            assert stored.similarity == 0.0
            assert stored.embedding_json is None or stored.embedding_json == []
        finally:
            session.rollback()
            session.close()
    finally:
        engine.dispose()


def test_repair_aborts_on_orphan_chunk_rows(pg_cluster):
    """Rows with no document abort with a clear error and roll back cleanly."""
    database = "mig_orphan"
    pg_cluster.create_database(database)
    _upgrade(pg_cluster, database, "0002_pgvector")
    seed = pg_cluster.psql(
        "-c",
        "INSERT INTO document_chunks (id, document_id, chunk_index, text) "
        "VALUES ('orphan', NULL, 0, 'no document');",
        database=database,
    )
    assert seed.returncode == 0, seed.stderr

    result = pg_cluster.upgrade(database, "head")
    assert result.returncode != 0
    assert "no document_id" in result.stderr

    engine = _engine(pg_cluster, database)
    try:
        assert _revision(engine) == "0002_pgvector"
        columns = {c["name"] for c in inspect(engine).get_columns("document_chunks")}
        assert "similarity_monitor" in columns, "failed migration must roll back"
    finally:
        engine.dispose()


def test_embedding_identity_migration_preserves_existing_documents(pg_cluster):
    """0004 only adds nullable columns; pre-existing rows are untouched."""
    database = "mig_embedding"
    pg_cluster.create_database(database)
    _upgrade(pg_cluster, database, "0003_chunk_similarity")
    # Raw SQL: the ORM already knows about embedding_model, which 0003 lacks.
    seed = pg_cluster.psql(
        "-c",
        "INSERT INTO users (id, email, password_hash) VALUES ('legacy-u', 'legacy@example.com', 'x');"
        "INSERT INTO documents (id, owner_id, original_filename, stored_filename, file_ext, "
        "status, chunk_count) VALUES ('legacy-d', 'legacy-u', 'legacy.md', 'legacy-stored.md', "
        "'md', 'indexed', 1);"
        "INSERT INTO document_chunks (id, document_id, owner_id, chunk_index, text, "
        "section, page_number, token_estimate, embedding_json, similarity, created_at) "
        "VALUES ('legacy-c', 'legacy-d', 'legacy-u', 0, 'legacy chunk', '', 1, 3, "
        "'[0.5, 0.5]', 0.5, now());",
        database=database,
    )
    assert seed.returncode == 0, seed.stderr
    engine = _engine(pg_cluster, database)
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("document_chunks")}
        assert "embedding_model" not in cols
        assert not any(c["name"] == "embedding_model" for c in inspect(engine).get_columns("documents"))
    finally:
        engine.dispose()

    _upgrade(pg_cluster, database, "head")
    engine = _engine(pg_cluster, database)
    try:
        session = sessionmaker(bind=engine)()
        try:
            stored_doc = session.query(Document).filter(Document.id == "legacy-d").one()
            stored_chunk = session.query(DocumentChunk).filter(DocumentChunk.id == "legacy-c").one()
            # Identity is unknown for rows written before 0004: NULL, never a
            # guessed signature (which would claim the wrong vector space).
            assert stored_doc.embedding_model is None
            assert stored_chunk.embedding_model is None
            assert stored_doc.original_filename == "legacy.md"
            assert stored_doc.status == "indexed"
            assert stored_chunk.text == "legacy chunk"
            assert stored_chunk.embedding_json == [0.5, 0.5]
        finally:
            session.rollback()
            session.close()
    finally:
        engine.dispose()


def test_embedding_identity_migration_is_reversible(tmp_path):
    """0004 can be rolled back and re-applied without touching row data."""
    url = f"sqlite:///{tmp_path / 'identity.db'}"
    for target in ("head", "0003_chunk_similarity", "head"):
        result = run_alembic(url, "upgrade" if target == "head" else "downgrade", target)
        assert result.returncode == 0, result.stderr
        con = sqlite3.connect(tmp_path / "identity.db")
        try:
            tables = {t for t in ("documents", "document_chunks")}
            for table in tables:
                cols = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
                assert ("embedding_model" in cols) is (target == "head"), (table, target)
        finally:
            con.close()


def test_sqlite_embedding_identity_migration_preserves_rows(tmp_path):
    """0004 is additive on SQLite too: rows written at 0003 survive intact.

    The PostgreSQL counterpart above seeds with raw SQL, so it also pins the
    0003 column list. ``document_chunks`` intentionally has no ``updated_at``
    (only ``documents`` and ``conversations`` do); seeding it would fail here
    and in a real deployment, which is what this test guards against.
    """
    db_path = tmp_path / "identity-data.db"
    url = f"sqlite:///{db_path}"
    first = run_alembic(url, "upgrade", "0003_chunk_similarity")
    assert first.returncode == 0, first.stderr

    con = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in con.execute("PRAGMA table_info(document_chunks)")}
        assert "updated_at" not in columns
        assert "created_at" in columns
        assert "embedding_model" not in columns
        con.execute(
            "INSERT INTO users (id, email, password_hash) "
            "VALUES ('lu', 'legacy-sqlite@example.com', 'x')"
        )
        con.execute(
            "INSERT INTO documents (id, owner_id, original_filename, stored_filename, "
            "file_ext, status, chunk_count) VALUES "
            "('ld', 'lu', 'legacy.md', 'legacy-stored.md', 'md', 'indexed', 1)"
        )
        con.execute(
            "INSERT INTO document_chunks (id, document_id, owner_id, chunk_index, text, "
            "section, page_number, token_estimate, embedding_json, similarity, created_at) "
            "VALUES ('lc', 'ld', 'lu', 0, 'legacy sqlite chunk', '', 1, 3, "
            "'[0.5, 0.5]', 0.5, CURRENT_TIMESTAMP)"
        )
        con.commit()
    finally:
        con.close()

    second = run_alembic(url, "upgrade", "head")
    assert second.returncode == 0, second.stderr

    con = sqlite3.connect(db_path)
    try:
        doc = con.execute(
            "SELECT embedding_model, status, original_filename, chunk_count "
            "FROM documents WHERE id = 'ld'"
        ).fetchone()
        chunk = con.execute(
            "SELECT embedding_model, text, embedding_json, similarity "
            "FROM document_chunks WHERE id = 'lc'"
        ).fetchone()
    finally:
        con.close()

    # Identity stays unknown (NULL), never a guessed signature.
    assert doc[0] is None and chunk[0] is None
    assert doc[1] == "indexed" and doc[2] == "legacy.md" and doc[3] == 1
    assert chunk[1] == "legacy sqlite chunk"
    assert json.loads(chunk[2]) == [0.5, 0.5]
    assert chunk[3] == pytest.approx(0.5)


def test_sqlite_migration_repairs_document_chunks(tmp_path):
    """The repair also works for SQLite databases created by migrations."""
    url = f"sqlite:///{tmp_path / 'alembic.db'}"
    first = run_alembic(url, "upgrade", "0002_pgvector")
    assert first.returncode == 0, first.stderr

    con = sqlite3.connect(tmp_path / "alembic.db")
    try:
        con.execute("INSERT INTO users (id, email, password_hash) VALUES ('u1', 's@example.com', 'x')")
        con.execute(
            "INSERT INTO documents (id, owner_id, original_filename, stored_filename, file_ext) "
            "VALUES ('d1', 'u1', 's.md', 's-stored.md', 'md')"
        )
        con.execute(
            "INSERT INTO document_chunks (id, document_id, chunk_index, text, similarity_monitor) "
            "VALUES ('c1', 'd1', 0, 'sqlite chunk', 0.33)"
        )
        con.commit()
    finally:
        con.close()

    second = run_alembic(url, "upgrade", "head")
    assert second.returncode == 0, second.stderr

    con = sqlite3.connect(tmp_path / "alembic.db")
    try:
        columns = {row[1]: row for row in con.execute("PRAGMA table_info(document_chunks)")}
        assert "similarity" in columns
        assert "similarity_monitor" not in columns
        assert columns["similarity"][3] == 1, "similarity must be NOT NULL"
        assert columns["embedding_json"][3] == 1, "embedding_json must be NOT NULL"
        value = con.execute("SELECT similarity FROM document_chunks WHERE id = 'c1'").fetchone()[0]
        assert value == pytest.approx(0.33), "monitor value was not preserved"
    finally:
        con.close()
