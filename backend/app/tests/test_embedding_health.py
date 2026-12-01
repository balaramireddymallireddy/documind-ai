"""Document-level embedding health and the re-index API.

Phase 5 exposes the vector-space identity that Phase 4 enforces. These tests pin
the contract the UI depends on:

* every state an owner can meet is reported with a reason and an action:
  healthy, stale, legacy/unverified, missing, failed, queued and running;
* the payload never contains a raw signature, so an OpenAI-compatible endpoint
  (deployment topology) cannot leak to a document owner;
* a re-index is explicit, asynchronous, owned, deduplicated and safe: a second
  request while a job is active is refused, a failing provider or a dimension
  mismatch keeps the previous index and records a failed job;
* another user's document is a 404 on every one of these endpoints.

The mock embedder keeps the tests deterministic and dependency-free; provider
behaviour is simulated by patching the pipeline's embedding call.
"""
import time
import uuid

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.models.models import Document, DocumentChunk, IngestionJob
from app.rag.providers import (
    ProviderError,
    embedding_signature,
    endpoint_fingerprint,
    signature_fingerprint,
)

from .conftest import indexed_doc


def _account(client) -> tuple[str, dict]:
    """A fresh account, so per-user counts and states are deterministic."""
    email = f"health-{uuid.uuid4().hex[:10]}@example.com"
    r = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "Password123", "display_name": "Health"},
    )
    assert r.status_code in (200, 201), r.text
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
    uid = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    return uid, headers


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


def _latest_job(db, doc_id: str) -> IngestionJob | None:
    return (
        db.query(IngestionJob)
        .filter(IngestionJob.document_id == doc_id)
        .order_by(IngestionJob.created_at.desc())
        .first()
    )


def _health(client, headers, doc_id) -> dict:
    r = client.get(f"/api/v1/documents/{doc_id}/embedding-health", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def _wait_health(client, headers, doc_id, *, until_job: bool = True, timeout: float = 15.0) -> dict:
    """Poll until no job is active *and* the document left the busy states.

    Both halves are required. The endpoint assembles its payload from two
    queries (the document row, then its latest job), so a poll can legally
    observe a finished job next to a document row that still says
    ``processing``. Returning on the terminal job alone would hand such a torn
    snapshot to the caller, which is what made this helper flaky under a fast
    worker; the second poll always sees the settled pair.
    """
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = _health(client, headers, doc_id)
        job = last.get("job")
        active = job is not None and job["status"] in ("queued", "running")
        busy = last["state"] in ("processing", "reindexing", "queued")
        if not active and not busy and (not until_job or job is not None):
            return last
        time.sleep(0.05)
    raise AssertionError(f"re-index did not finish in time: {last}")


def _switch_space(monkeypatch, *, dims: int = 384, provider: str = "mock", model: str = "mock-embed-1"):
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", provider)
    monkeypatch.setattr(s, "embedding_model", model)
    monkeypatch.setattr(s, "embedding_dimensions", dims)
    return s


def _set_stored_identity(doc_id: str, signature: str | None) -> None:
    """Rewrite the stored identity of a document and its chunks (legacy rows)."""
    db = get_session_factory()()
    try:
        db.query(Document).filter(Document.id == doc_id).update(
            {Document.embedding_model: signature}, synchronize_session=False
        )
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).update(
            {DocumentChunk.embedding_model: signature}, synchronize_session=False
        )
        db.commit()
    finally:
        db.close()


# ------------------------------------------------------------------- states


def test_healthy_document_is_current_and_ready(client):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")

    health = _health(client, headers, doc_id)
    assert health["state"] == "current"
    assert health["compatible"] is True
    assert health["ready_for_retrieval"] is True
    assert health["recommended_action"] == "none"
    assert health["active"]["label"].startswith(get_settings().embedding_provider)
    assert health["active"]["dimensions"] == get_settings().embedding_dimensions
    assert health["stored"]["fingerprint"] == signature_fingerprint(embedding_signature())
    # The latest job is reported (so a success or a failure is visible), but it
    # does not change the state of a healthy document.
    assert health["job"]["status"] == "done"


def test_stale_document_is_reported_with_a_safe_reason(client, monkeypatch):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    _switch_space(monkeypatch, dims=384)

    health = _health(client, headers, doc_id)
    assert health["state"] == "stale"
    assert health["compatible"] is False
    assert health["ready_for_retrieval"] is False
    assert health["recommended_action"] == "reindex"
    assert health["stored"]["dimensions"] == 256  # written before the switch
    assert health["stored"]["dimensions"] != health["active"]["dimensions"]
    assert health["stored"]["fingerprint"] != health["active"]["fingerprint"]
    assert "not searchable" in health["reason"]
    assert health["stored"]["label"] in health["reason"]

    # The document list carries the same health, without an extra lookup.
    listed = client.get("/api/v1/documents", headers=headers).json()["items"]
    stale = next(d for d in listed if d["id"] == doc_id)
    assert stale["index_state"] == "stale"
    assert stale["embedding"]["state"] == "stale"


def test_legacy_unversioned_rows_are_reported_as_legacy(client, monkeypatch):
    """NULL identities cannot be proven compatible under a real provider."""
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    _set_stored_identity(doc_id, None)
    _switch_space(monkeypatch, dims=384, provider="sentence_transformers", model="fake-mini")

    health = _health(client, headers, doc_id)
    assert health["state"] == "stale"
    assert health["compatible"] is False
    assert health["recommended_action"] == "reindex"
    assert health["stored"]["label"] == "unversioned legacy vectors"
    assert "before embedding identities existed" in health["reason"]


def test_unversioned_rows_stay_compatible_under_mock(client):
    """Legacy NULL rows were written by the mock embedder, so mock can search them."""
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    _set_stored_identity(doc_id, None)

    health = _health(client, headers, doc_id)
    assert health["compatible"] is True
    assert health["state"] == "current"
    assert health["stored"]["label"] == "unversioned legacy vectors"


def test_legacy_openai_signature_is_unverified_not_assumed_equal(client, monkeypatch):
    """A generation-1 openai_compatible signature never recorded its endpoint."""
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    s = _switch_space(
        monkeypatch, dims=256, provider="openai_compatible", model="text-embedding-3-small"
    )
    monkeypatch.setattr(s, "embedding_base_url", "https://gateway-a.example/v1")
    _set_stored_identity(doc_id, "openai_compatible:text-embedding-3-small:256")

    health = _health(client, headers, doc_id)
    assert health["state"] == "stale"
    assert health["compatible"] is False
    assert "endpoint unrecorded" in health["stored"]["label"]
    assert "cannot be proven" in health["reason"]
    # No endpoint ever appears in the payload, only its fingerprint.
    dumped = str(health)
    assert "gateway-a.example" not in dumped
    assert health["active"]["endpoint_fingerprint"] == endpoint_fingerprint(
        "https://gateway-a.example/v1"
    )


def test_endpoint_switch_keeps_the_host_out_of_the_payload(client, monkeypatch):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    s = _switch_space(
        monkeypatch, dims=256, provider="openai_compatible", model="text-embedding-3-small"
    )
    monkeypatch.setattr(s, "embedding_base_url", "https://gateway-b.example/v1")
    _set_stored_identity(
        doc_id, "v2:openai_compatible:text-embedding-3-small:256:https://gateway-a.example/v1"
    )

    health = _health(client, headers, doc_id)
    assert health["state"] == "stale"
    assert health["stored"]["endpoint_fingerprint"] == endpoint_fingerprint(
        "https://gateway-a.example/v1"
    )
    assert health["stored"]["endpoint_fingerprint"] != health["active"]["endpoint_fingerprint"]
    assert "gateway-a.example" not in str(health)


def test_indexed_document_without_chunks_is_missing(client):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete()
        doc = _doc_row(db, doc_id)
        doc.chunk_count = 0
        db.commit()
    finally:
        db.close()

    health = _health(client, headers, doc_id)
    assert health["state"] == "missing"
    assert health["compatible"] is True  # the recorded identity still matches
    assert health["ready_for_retrieval"] is False
    assert health["recommended_action"] == "reprocess"
    assert "No vectors" in health["reason"]

    r = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
    assert r.status_code == 400
    assert "no usable index" in r.json()["detail"]


def test_failed_document_recommends_reprocess_with_its_error(client):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        doc = _doc_row(db, doc_id)
        doc.status = "failed"
        doc.error_message = "No readable text found."
        db.commit()
    finally:
        db.close()

    health = _health(client, headers, doc_id)
    assert health["state"] == "failed"
    assert health["recommended_action"] == "reprocess"
    assert "No readable text" in health["reason"]

    r = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
    assert r.status_code == 400


# ---------------------------------------------------------------- ownership


def test_another_users_document_is_not_disclosed(client):
    _uid, headers = _account(client)
    _other_uid, other = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nPrivate office code 4417.\n")

    assert client.get(f"/api/v1/documents/{doc_id}/embedding-health", headers=other).status_code == 404
    assert client.post(f"/api/v1/documents/{doc_id}/reindex", headers=other).status_code == 404
    assert client.get(f"/api/v1/documents/{doc_id}/status", headers=other).status_code == 404


def test_reindex_requires_authentication(client):
    assert client.post("/api/v1/documents/does-not-matter/reindex").status_code in (401, 403)
    assert client.get("/api/v1/documents/does-not-matter/embedding-health").status_code in (401, 403)


# ---------------------------------------------------------------- re-indexing


def test_reindex_api_rebuilds_a_stale_document(client, monkeypatch):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        before_chunks = _chunk_ids(db, doc_id)
        original_filename = _doc_row(db, doc_id).original_filename
    finally:
        db.close()

    _switch_space(monkeypatch, dims=384)
    assert _health(client, headers, doc_id)["state"] == "stale"

    r = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["document_id"] == doc_id
    assert body["job_id"]
    assert body["job_status"] in ("queued", "running")
    assert body["embedding"]["recommended_action"] in ("wait", "none")

    health = _wait_health(client, headers, doc_id)
    assert health["state"] == "current", health
    assert health["ready_for_retrieval"] is True
    assert health["job"]["status"] == "done"
    assert health["job"]["error"] == ""
    assert health["stored"]["fingerprint"] == signature_fingerprint(embedding_signature())

    db = get_session_factory()()
    try:
        doc = _doc_row(db, doc_id)
        assert doc.status == "indexed"
        assert doc.original_filename == original_filename
        chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
        assert chunks and all(c.embedding_model == doc.embedding_model for c in chunks)
        assert all(len(c.embedding_json) == 384 for c in chunks)
        assert not set(c.id for c in chunks) & set(before_chunks)
        # A completed job is no longer "active": the document can be used again.
        assert _latest_job(db, doc_id).status == "done"
    finally:
        db.close()


def test_reindex_api_is_idempotent(client, monkeypatch):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    _switch_space(monkeypatch, dims=384)

    for _ in range(2):
        r = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
        assert r.status_code == 202, r.text
        health = _wait_health(client, headers, doc_id)
        assert health["state"] == "current", health

    db = get_session_factory()()
    try:
        rows = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
        indexes = [c.chunk_index for c in rows]
        assert len(indexes) == len(set(indexes))
    finally:
        db.close()


def test_duplicate_reindex_requests_are_refused(client, monkeypatch):
    """Two clicks must not start two swaps of the same document."""
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    _switch_space(monkeypatch, dims=384)

    def blocked(*_args, **_kwargs):
        return None

    with monkeypatch.context() as m:
        m.setattr("app.ingestion.pipeline.process_document", blocked)
        first = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
        assert first.status_code == 202, first.text

        # The job is queued and therefore active: no second job may start.
        health = _health(client, headers, doc_id)
        assert health["state"] == "queued"
        assert health["job"]["status"] == "queued"
        assert health["recommended_action"] == "wait"

        second = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
        assert second.status_code == 409
        assert "already running" in second.json()["detail"]

        reprocess = client.post(f"/api/v1/documents/{doc_id}/reprocess", headers=headers)
        assert reprocess.status_code == 409

        db = get_session_factory()()
        try:
            active = (
                db.query(IngestionJob)
                .filter(
                    IngestionJob.document_id == doc_id,
                    IngestionJob.status.in_(("queued", "running")),
                )
                .all()
            )
            assert len(active) == 1, "exactly one job may be active for this document"
        finally:
            db.close()


def test_reindex_survives_a_provider_outage_and_keeps_the_old_index(client, monkeypatch):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        old_signature = _doc_row(db, doc_id).embedding_model
        old_chunks = _chunk_ids(db, doc_id)
    finally:
        db.close()
    _switch_space(monkeypatch, dims=384)

    def boom(_texts):
        raise ProviderError("simulated provider outage")

    with monkeypatch.context() as m:
        m.setattr("app.ingestion.pipeline.embed_texts", boom)
        r = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
        assert r.status_code == 202, r.text
        health = _wait_health(client, headers, doc_id)

    assert health["job"]["status"] == "failed"
    assert "simulated provider outage" in health["job"]["error"]
    # The document keeps its previous vector space and its previous vectors.
    assert health["state"] == "stale"
    assert health["stored"]["fingerprint"] == signature_fingerprint(old_signature)
    assert health["recommended_action"] == "reindex"

    db = get_session_factory()()
    try:
        doc = _doc_row(db, doc_id)
        assert doc.status == "indexed"
        assert doc.embedding_model == old_signature
        assert _chunk_ids(db, doc_id) == old_chunks
    finally:
        db.close()


def test_dimension_mismatch_fails_the_job_without_writing(client, monkeypatch):
    """A provider that returns the wrong width must never be stored."""
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        old_signature = _doc_row(db, doc_id).embedding_model
        old_chunks = _chunk_ids(db, doc_id)
    finally:
        db.close()

    s = _switch_space(
        monkeypatch, dims=256, provider="openai_compatible", model="text-embedding-3-small"
    )
    monkeypatch.setattr(s, "embedding_base_url", "https://gateway-a.example/v1")
    monkeypatch.setattr(s, "embedding_api_key", "test-key")

    # The remote returns 8 dimensions for a 256-dimension deployment.
    monkeypatch.setattr(
        "app.rag.providers._post_json",
        lambda *_a, **_k: {"data": [{"embedding": [0.1] * 8}]},
    )
    r = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
    assert r.status_code == 202, r.text
    health = _wait_health(client, headers, doc_id)

    assert health["job"]["status"] == "failed"
    assert "dimensional" in health["job"]["error"]
    assert health["state"] == "stale"
    assert health["stored"]["fingerprint"] == signature_fingerprint(old_signature)

    db = get_session_factory()()
    try:
        assert _chunk_ids(db, doc_id) == old_chunks
        assert _doc_row(db, doc_id).embedding_model == old_signature
    finally:
        db.close()


def test_reindex_offers_no_shortcut_around_ownership_or_state(client):
    """Re-indexing a current document is allowed, but it does not skip checks."""
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")

    r = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
    assert r.status_code == 202, r.text
    health = _wait_health(client, headers, doc_id)
    assert health["state"] == "current"
    assert health["job"]["status"] == "done"


def test_a_provider_switch_never_starts_a_reindex(client, monkeypatch):
    """Changing the vector space reports work; it never performs it silently."""
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        jobs_before = db.query(IngestionJob).filter(IngestionJob.document_id == doc_id).count()
        chunks_before = _chunk_ids(db, doc_id)
        signature_before = _doc_row(db, doc_id).embedding_model
    finally:
        db.close()

    _switch_space(monkeypatch, dims=384)
    # Reading the status (what a browser or a probe does) must not write.
    assert client.get("/api/v1/documents", headers=headers).status_code == 200
    assert client.get(f"/api/v1/documents/{doc_id}/embedding-health", headers=headers).status_code == 200
    assert client.get("/api/v1/embeddings/status", headers=headers).status_code == 200

    db = get_session_factory()()
    try:
        assert db.query(IngestionJob).filter(IngestionJob.document_id == doc_id).count() == jobs_before
        assert _chunk_ids(db, doc_id) == chunks_before
        assert _doc_row(db, doc_id).embedding_model == signature_before
    finally:
        db.close()
    assert _health(client, headers, doc_id)["state"] == "stale"


def test_operator_plan_reports_missing_documents_as_reprocess(client):
    """The corpus plan must not silently skip a document without vectors."""
    from app.ingestion.reindex import ACTION_REPROCESS, plan_reindex

    uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete()
        doc = _doc_row(db, doc_id)
        doc.chunk_count = 0
        db.commit()

        plan = plan_reindex(db, owner_id=uid)
        candidate = next(c for c in plan.candidates if c.document_id == doc_id)
        assert candidate.state == "missing"
        assert candidate.action == ACTION_REPROCESS
        assert candidate.needs_reindex is False
        assert plan.missing_documents == 1
        assert plan.reprocess == 1
        assert plan.affected == 0
    finally:
        db.close()


def test_corpus_status_counts_a_missing_document(client):
    _uid, headers = _account(client)
    doc_id, _status = indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    db = get_session_factory()()
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete()
        doc = _doc_row(db, doc_id)
        doc.chunk_count = 0
        db.commit()
    finally:
        db.close()

    body = client.get("/api/v1/embeddings/status", headers=headers).json()
    assert body["corpus"]["documents_missing"] == 1
    assert body["ready"] is False
    assert any("reprocessed" in reason for reason in body["reasons"])
    assert "gateway" not in str(body)


def test_embeddings_status_never_returns_raw_signatures(client, monkeypatch):
    _uid, headers = _account(client)
    indexed_doc(client, headers, b"# Notes\n\nThe office code is 4417.\n")
    s = _switch_space(
        monkeypatch, dims=256, provider="openai_compatible", model="text-embedding-3-small"
    )
    monkeypatch.setattr(s, "embedding_base_url", "https://gateway-a.example/v1/path")

    body = client.get("/api/v1/embeddings/status", headers=headers).json()
    dumped = str(body)
    assert "gateway-a.example" not in dumped
    assert "signature" not in body["identity"]
    assert body["identity"]["fingerprint"]
    assert all(item["stored_label"] for item in body["stale_documents"])
    assert not any("stored_signature" in item for item in body["stale_documents"])


def test_wait_health_ignores_a_torn_snapshot_with_a_finished_job(monkeypatch):
    """A terminal job next to a still-processing document is not settled.

    The health endpoint reads the document row and then its latest job, so the
    two can disagree for one poll cycle when the worker finishes in between.
    Waiting on the job alone returned that torn snapshot and made the re-index
    tests flaky; the helper must poll until both readings agree.
    """
    torn = {"state": "reindexing", "job": {"status": "done"}}
    settled = {"state": "current", "job": {"status": "done"}}
    calls: list[int] = []

    def fake_health(_client, _headers, _doc_id):
        calls.append(1)
        return torn if len(calls) == 1 else settled

    monkeypatch.setattr("app.tests.test_embedding_health._health", fake_health)
    snapshot = _wait_health(object(), {}, "doc")

    assert snapshot == settled
    assert len(calls) == 2, "the first (torn) snapshot must not be trusted"
