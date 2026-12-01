"""Safe re-indexing workflow: plan, apply, failure handling and recovery.

Re-indexing migrates a corpus into a new embedding vector space. These tests
pin the operator-visible contract:

* the plan is read-only and reports exactly which documents would be affected;
* a successful re-index replaces the vectors but never the document identity,
  owner, file, metadata or conversations;
* a failed re-index keeps the last usable index (chunks, signature, status);
* a mixed corpus never compares vectors from two spaces;
* a broken provider aborts instead of silently falling back to mock;
* the operator CLI is a dry run unless it is given ``--apply`` *and* the
  target vector-space signature.

Every test uses its own account, so the shared test database cannot make the
counts flaky.
"""
import json
import os
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.ingestion.reindex import (
    ACTION_REINDEX,
    ACTION_REPROCESS,
    plan_reindex,
    reindex_document,
    reindex_documents,
)
from app.models.models import Document, DocumentChunk
from app.rag.providers import ProviderError, embedding_signature, signature_fingerprint
from app.rag.retrieval import incompatible_embedding_models, retrieve
from app.services.embedding_status import corpus_index_status, embedding_readiness

from .conftest import indexed_doc

ROOT = Path(__file__).resolve().parents[3]


def _account(client) -> tuple[str, dict]:
    """A fresh account, so document counts in this test are deterministic."""
    email = f"reindex-{uuid.uuid4().hex[:10]}@example.com"
    r = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "Password123", "display_name": "Reindex"},
    )
    if r.status_code == 409:
        r = client.post(
            "/api/v1/auth/login", json={"email": email, "password": "Password123"}
        )
    assert r.status_code in (200, 201), r.text
    token = r.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    uid = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    return uid, headers


def _switch_vector_space(monkeypatch, *, dims: int = 384, provider: str = "mock", model: str = "mock-embed-1"):
    """Point the application at another vector space (same provider, new width)."""
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", provider)
    monkeypatch.setattr(s, "embedding_model", model)
    monkeypatch.setattr(s, "embedding_dimensions", dims)
    return s


def _doc_row(db, doc_id: str) -> Document:
    return db.query(Document).filter(Document.id == doc_id).one()


def _chunk_ids(db, doc_id: str) -> list[str]:
    return [
        c.id
        for c in db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    ]


# ----------------------------------------------------------------- the plan

def test_plan_is_read_only_and_counts_affected_documents(client, monkeypatch):
    uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")

    db = get_session_factory()()
    try:
        before = _doc_row(db, doc_id)
        before_signature = before.embedding_model
        old_signature = before_signature
        before_chunks = _chunk_ids(db, doc_id)

        plan = plan_reindex(db, owner_id=uid)
        assert plan.total_documents == 1
        assert plan.current_documents == 1
        assert plan.affected == 0
        assert plan.candidates == []

        # Switch to another vector space: the document is now stale.
        _switch_vector_space(monkeypatch)
        plan = plan_reindex(db, owner_id=uid)
        candidate = next(c for c in plan.candidates if c.document_id == doc_id)
        assert candidate.needs_reindex is True
        assert candidate.action == ACTION_REINDEX
        assert candidate.state == "stale"
        assert candidate.stored_signature == old_signature
        assert plan.affected == 1
        assert plan.stale_documents == 1

        # The plan changed nothing.
        after = _doc_row(db, doc_id)
        assert after.embedding_model == before_signature
        assert _chunk_ids(db, doc_id) == before_chunks
    finally:
        db.close()


def test_plan_on_an_empty_corpus_is_safe(client):
    db = get_session_factory()()
    try:
        plan = plan_reindex(db, owner_id="no-such-owner")
        assert plan.total_documents == 0
        assert plan.affected == 0
        assert plan.blocked == 0
        assert plan.candidates == []
    finally:
        db.close()


def test_plan_marks_a_failed_document_for_reprocess(client, monkeypatch):
    """A failed document has no usable index: it needs a re-ingest, not a re-embed."""
    uid, headers = _account(client)
    doc_id, _ = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        doc = _doc_row(db, doc_id)
        doc.status = "failed"
        doc.error_message = "simulated failure"
        db.commit()
        plan = plan_reindex(db, owner_id=uid)
        candidate = next(c for c in plan.candidates if c.document_id == doc_id)
        assert candidate.action == ACTION_REPROCESS
        assert candidate.needs_reindex is False
        assert plan.reprocess == 1
        assert plan.affected == 0
    finally:
        db.close()


# ------------------------------------------------------------- the migration

def test_reindex_replaces_vectors_and_preserves_identity(client, monkeypatch):
    uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")

    db = get_session_factory()()
    try:
        before = _doc_row(db, doc_id)
        old_signature = before.embedding_model
        before_chunks = _chunk_ids(db, doc_id)
        assert before_chunks
    finally:
        db.close()

    _switch_vector_space(monkeypatch)
    new_signature = embedding_signature()
    assert new_signature != old_signature

    db = get_session_factory()()
    try:
        outcome = reindex_document(db, doc_id)
        assert outcome["status"] == "reindexed", outcome
        assert outcome["chunks"] == len(before_chunks)
        assert outcome["previous_signature"] == old_signature
        assert outcome["signature"] == new_signature

        after = _doc_row(db, doc_id)
        # Identity, ownership and metadata are untouched.
        assert after.id == before.id
        assert after.owner_id == before.owner_id == uid
        assert after.original_filename == before.original_filename
        assert after.sha256 == before.sha256
        assert after.stored_filename == before.stored_filename
        # The vectors are new.
        assert after.embedding_model == new_signature
        assert after.status == "indexed"
        assert after.chunk_count == len(before_chunks)
        new_chunks = _chunk_ids(db, doc_id)
        assert len(new_chunks) == len(before_chunks)
        assert not set(new_chunks) & set(before_chunks), "chunks must be replaced, not duplicated"
        rows = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
        assert all(c.embedding_model == new_signature for c in rows)
        assert all(len(c.embedding_json) == 384 for c in rows)
    finally:
        db.close()


def test_reindex_keeps_conversations_and_permissions(client, monkeypatch):
    """The migration only touches vectors: chat history stays intact."""
    uid, headers = _account(client)
    doc_id, _ = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    conv = client.post("/api/v1/conversations", json={"title": "Keep me"}, headers=headers)
    assert conv.status_code in (200, 201), conv.text
    conv_id = conv.json()["id"]
    client.post(
        "/api/v1/chat",
        json={"question": "What is the office code?", "conversation_id": conv_id},
        headers=headers,
    )

    _switch_vector_space(monkeypatch)
    db = get_session_factory()()
    try:
        reindex_document(db, doc_id)
    finally:
        db.close()

    listing = client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["title"] == "Keep me"
    messages = client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
    assert messages.status_code == 200
    assert messages.json()


def test_reindex_is_idempotent_and_creates_no_duplicate_chunks(client, monkeypatch):
    uid, headers = _account(client)
    doc_id, _ = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    _switch_vector_space(monkeypatch)

    db = get_session_factory()()
    try:
        first = reindex_document(db, doc_id)
        second = reindex_document(db, doc_id)
        assert first["status"] == "reindexed" and second["status"] == "reindexed"
        rows = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
        indexes = [c.chunk_index for c in rows]
        assert len(indexes) == len(set(indexes)), "chunk indexes must stay unique"
        assert len(rows) == first["chunks"]
    finally:
        db.close()


def test_reindex_keeps_the_previous_index_when_the_provider_fails(client, monkeypatch):
    uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")

    db = get_session_factory()()
    try:
        old_signature = _doc_row(db, doc_id).embedding_model
        before_chunks = _chunk_ids(db, doc_id)
    finally:
        db.close()

    def boom(_texts):
        raise ProviderError("simulated provider outage")

    with monkeypatch.context() as m:
        m.setattr("app.ingestion.reindex.embed_texts", boom)
        db = get_session_factory()()
        try:
            outcome = reindex_document(db, doc_id)
        finally:
            db.close()

    assert outcome["status"] == "error"
    assert "simulated provider outage" in outcome["error"]
    assert outcome["previous_signature"] == old_signature

    db = get_session_factory()()
    try:
        doc = _doc_row(db, doc_id)
        assert doc.embedding_model == old_signature
        assert doc.status == "indexed"
        assert _chunk_ids(db, doc_id) == before_chunks
    finally:
        db.close()


def test_reindex_rolls_back_when_the_index_swap_fails(client, monkeypatch):
    """A failure inside the swap transaction restores the previous index."""
    uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")

    db = get_session_factory()()
    try:
        old_signature = _doc_row(db, doc_id).embedding_model
        before_chunks = _chunk_ids(db, doc_id)
    finally:
        db.close()

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated mirror failure")

    with monkeypatch.context() as m:
        m.setattr("app.ingestion.reindex.vector_store.write_embeddings", boom)
        db = get_session_factory()()
        try:
            outcome = reindex_document(db, doc_id)
        finally:
            db.close()

    assert outcome["status"] == "error"
    assert "index swap failed" in outcome["error"]

    db = get_session_factory()()
    try:
        doc = _doc_row(db, doc_id)
        assert doc.embedding_model == old_signature
        assert doc.status == "indexed"
        assert _chunk_ids(db, doc_id) == before_chunks
    finally:
        db.close()


def test_batched_reindex_continues_after_a_failure(client, monkeypatch):
    uid, headers = _account(client)
    good_id, _ = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    bad_id, _ = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4418.\n")
    _switch_vector_space(monkeypatch)

    from app.rag.providers import embed_texts

    real_embed = embed_texts
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 2:  # the second document fails
            raise ProviderError("simulated provider outage")
        return real_embed(texts)

    with monkeypatch.context() as m:
        m.setattr("app.ingestion.reindex.embed_texts", flaky)
        db = get_session_factory()()
        try:
            summary = reindex_documents(db, [good_id, bad_id], batch_size=1)
        finally:
            db.close()

    assert summary["processed"] == 2
    assert summary["succeeded"] == 1
    assert summary["failed"] == 1
    statuses = {r["document_id"]: r["status"] for r in summary["results"]}
    assert statuses[good_id] == "reindexed"
    assert statuses[bad_id] == "error"


# ------------------------------------------------------------- mixed corpus

def test_mixed_corpus_never_returns_foreign_vectors(client, monkeypatch):
    """After a provider switch, old vectors must not be compared with new ones."""
    uid, headers = _account(client)
    old_id, _old_status = indexed_doc(client, headers, b"# Old\n\nThe old code is 1111.\n")
    _switch_vector_space(monkeypatch)
    new_id, _new_status = indexed_doc(client, headers, b"# New\n\nThe new code is 2222.\n")

    db = get_session_factory()()
    try:
        old_signature = _doc_row(db, old_id).embedding_model
        assert _doc_row(db, new_id).embedding_model != old_signature
    finally:
        db.close()

    monkeypatch.setattr(get_settings(), "retrieval_min_score", -1.0)
    db = get_session_factory()()
    try:
        hits = retrieve(db, uid, "code")
        found = {h["document_id"] for h in hits}
        assert old_id not in found, "vectors from the old space must not be compared"
        assert new_id in found
        assert old_signature in incompatible_embedding_models(db, uid)
    finally:
        db.close()


def test_stale_documents_are_reported_to_the_owner(client, monkeypatch):
    uid, headers = _account(client)
    doc_id, _ = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    _switch_vector_space(monkeypatch)

    status = client.get("/api/v1/embeddings/status", headers=headers)
    assert status.status_code == 200
    body = status.json()
    assert body["identity"]["fingerprint"] == signature_fingerprint(embedding_signature())
    assert "signature" not in body["identity"]
    assert body["corpus"]["documents_stale"] == 1
    assert body["corpus"]["documents_needing_reindex"] == 1
    assert body["ready"] is False
    assert any("re-index" in reason for reason in body["reasons"])
    assert [d["id"] for d in body["stale_documents"]] == [doc_id]

    listed = client.get("/api/v1/documents", headers=headers).json()
    stale = next(d for d in listed["items"] if d["id"] == doc_id)
    assert stale["index_state"] == "stale"


def test_readiness_reports_the_embedding_state_without_secrets(client):
    body = client.get("/api/ready").json()
    assert body["status"] == "ready"
    embeddings = body["embeddings"]
    assert embeddings["provider"] == get_settings().embedding_provider
    assert embeddings["fingerprint"] == signature_fingerprint(embedding_signature())
    # The probe is unauthenticated: it must not disclose the raw signature,
    # which carries the endpoint for OpenAI-compatible providers.
    assert "signature" not in embeddings
    assert "documents_needing_reindex" in embeddings
    dumped = json.dumps(body).lower()
    assert "api_key" not in dumped
    assert "apikey" not in dumped
    assert "password" not in dumped


def test_corpus_status_counts_every_state(client):
    uid, headers = _account(client)
    doc_id, _ = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        counts = corpus_index_status(db, uid)
        assert counts["documents_total"] == 1
        assert counts["documents_current"] == 1
        assert counts["documents_stale"] == 0
        assert counts["documents_needing_reindex"] == 0
        readiness = embedding_readiness(db, uid)
        assert readiness["ready"] is True
    finally:
        db.close()


# ------------------------------------------------------------- provider bugs

def test_broken_provider_is_never_downgraded_to_mock(client, monkeypatch):
    """A real provider that cannot load must fail loudly, not embed with mock."""
    uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")

    db = get_session_factory()()
    try:
        old_signature = _doc_row(db, doc_id).embedding_model
    finally:
        db.close()

    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "sentence_transformers")
    monkeypatch.setattr(s, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setattr(s, "embedding_dimensions", 384)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # forces ImportError

    with pytest.raises(ProviderError) as exc:
        from app.rag.providers import embed_texts

        embed_texts(["alpha"])
    assert "sentence-transformers" in str(exc.value)

    # The re-index refuses to run and reports the failure instead of writing
    # mock vectors into the MiniLM vector space.
    db = get_session_factory()()
    try:
        outcome = reindex_document(db, doc_id)
    finally:
        db.close()
    assert outcome["status"] == "error"
    assert outcome["signature"] is None
    db = get_session_factory()()
    try:
        assert _doc_row(db, doc_id).embedding_model == old_signature
        assert _doc_row(db, doc_id).status == "indexed"
    finally:
        db.close()


# --------------------------------------------------------------- operator CLI

def _cli_env(tmp_path: Path, *, dimensions: int = 256) -> dict:
    storage = tmp_path / "storage"
    storage.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        {
            "ENVIRONMENT": "test",
            "DATABASE_URL": f"sqlite:///{tmp_path / 'cli.db'}",
            "STORAGE_DIR": str(storage),
            "JWT_SECRET": "cli-test-secret-not-for-production",
            "EMBEDDING_PROVIDER": "mock",
            "EMBEDDING_MODEL": "mock-embed-1",
            "EMBEDDING_DIMENSIONS": str(dimensions),
            "PYTHONPATH": str(ROOT / "backend"),
        }
    )
    return env


def _create_cli_schema(env: dict) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from app.models import models  # noqa: F401  (register the tables)\n"
                "from app.db.session import Base, get_engine\n"
                "Base.metadata.create_all(get_engine())"
            ),
        ],
        env=env,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _seed_cli_document(
    env: dict, *, signature: str = "mock:mock-embed-1:256", dims: int = 256
) -> tuple[str, Path]:
    """Insert one indexed document (with its file) into the CLI's database."""
    db_file = env["DATABASE_URL"].replace("sqlite:///", "")
    owner = uuid.uuid4().hex
    doc = uuid.uuid4().hex
    stored = f"{uuid.uuid4().hex}.md"
    docstore = Path(env["STORAGE_DIR"]) / "docstore" / owner
    docstore.mkdir(parents=True, exist_ok=True)
    (docstore / stored).write_text("# Notes\n\nThe office code is 4417.\n", encoding="utf-8")

    con = sqlite3.connect(db_file)
    try:
        con.execute(
            "INSERT INTO users (id, email, password_hash, display_name, is_active, created_at)"
            " VALUES (?,?,?,?,?,datetime('now'))",
            (owner, f"{owner}@example.com", "x", "CLI", 1),
        )
        con.execute(
            "INSERT INTO documents (id, owner_id, original_filename, stored_filename, content_type,"
            " file_ext, file_size, sha256, page_count, status, error_message, chunk_count,"
            " embedding_model, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'),datetime('now'))",
            (
                doc,
                owner,
                "notes.md",
                stored,
                "text/markdown",
                "md",
                31,
                "abc",
                1,
                "indexed",
                "",
                1,
                signature,
            ),
        )
        con.execute(
            "INSERT INTO document_chunks (id, document_id, owner_id, chunk_index, text, page_number,"
            " section, embedding_json, embedding_model, similarity, token_estimate, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,datetime('now'))",
            (
                uuid.uuid4().hex,
                doc,
                owner,
                0,
                "The office code is 4417.",
                1,
                "",
                json.dumps([0.1] * dims),
                signature,
                0.0,
                8,
            ),
        )
        con.commit()
    finally:
        con.close()
    return doc, Path(db_file)


def _run_cli(args: list[str], env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "reindex_embeddings.py"), *args],
        env=env,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _cli_document_row(db_file: Path, doc_id: str) -> tuple:
    con = sqlite3.connect(db_file)
    try:
        return con.execute(
            "SELECT embedding_model, status, chunk_count FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
    finally:
        con.close()


def _cli_chunk_rows(db_file: Path, doc_id: str) -> list:
    con = sqlite3.connect(db_file)
    try:
        return con.execute(
            "SELECT id, embedding_model, embedding_json FROM document_chunks WHERE document_id = ?",
            (doc_id,),
        ).fetchall()
    finally:
        con.close()


def test_cli_dry_run_writes_nothing(tmp_path):
    env = _cli_env(tmp_path, dimensions=384)
    _create_cli_schema(env)
    doc_id, db_file = _seed_cli_document(env)

    result = _run_cli([], env)
    assert result.returncode == 0, result.stderr
    assert "Dry run" in result.stdout
    assert "would re-index" in result.stdout
    assert doc_id in result.stdout, "the plan must name the affected document"

    # Nothing was written.
    assert _cli_document_row(db_file, doc_id) == ("mock:mock-embed-1:256", "indexed", 1)
    assert len(_cli_chunk_rows(db_file, doc_id)) == 1


def test_cli_refuses_to_apply_without_the_target_signature(tmp_path):
    env = _cli_env(tmp_path, dimensions=384)
    _create_cli_schema(env)
    doc_id, db_file = _seed_cli_document(env)

    # Wrong signature: the operator did not acknowledge the target space.
    result = _run_cli(["--apply", "--signature", "mock:mock-embed-1:256"], env)
    assert result.returncode == 2
    assert "signature mismatch" in result.stderr
    assert _cli_document_row(db_file, doc_id) == ("mock:mock-embed-1:256", "indexed", 1)

    # No signature at all: the run is refused.
    result = _run_cli(["--apply"], env)
    assert result.returncode == 2
    assert "--signature" in result.stderr
    assert _cli_document_row(db_file, doc_id) == ("mock:mock-embed-1:256", "indexed", 1)


def test_cli_apply_migrates_the_corpus_in_batches(tmp_path):
    env = _cli_env(tmp_path, dimensions=384)
    _create_cli_schema(env)
    doc_id, db_file = _seed_cli_document(env)

    result = _run_cli(
        ["--apply", "--signature", "mock:mock-embed-1:384", "--batch-size", "1"], env
    )
    assert result.returncode == 0, result.stderr
    assert "processed=1 succeeded=1" in result.stdout

    signature, status, chunk_count = _cli_document_row(db_file, doc_id)
    assert signature == "mock:mock-embed-1:384"
    assert status == "indexed"
    rows = _cli_chunk_rows(db_file, doc_id)
    assert len(rows) == chunk_count == 1
    assert rows[0][1] == "mock:mock-embed-1:384"
    assert len(json.loads(rows[0][2])) == 384


def test_cli_reports_an_unusable_provider_without_writing(tmp_path):
    env = _cli_env(tmp_path, dimensions=384)
    env["EMBEDDING_PROVIDER"] = "sentence_transformers"
    env["EMBEDDING_MODEL"] = "documind/model-that-does-not-exist"
    env["EMBEDDING_LOCAL_FILES_ONLY"] = "true"
    _create_cli_schema(env)
    doc_id, db_file = _seed_cli_document(env)

    result = _run_cli(["--apply", "--signature", "mock:mock-embed-1:384"], env)
    assert result.returncode == 2
    assert "not usable" in result.stderr
    assert _cli_document_row(db_file, doc_id) == ("mock:mock-embed-1:256", "indexed", 1)
