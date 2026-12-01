"""Embedding provider identity and vector-space safety.

The real sentence-transformers model is optional and heavy, so these tests
never load it: the provider is exercised through a stub module, and a subprocess
check proves that importing the application does not import torch at all.
What is verified here is the behaviour that protects stored data:

* lazily loaded provider with actionable errors, never a silent mock fallback;
* provider:model:dimensions signature recorded on documents and chunks;
* retrieval only compares vectors from the same signature;
* an incompatible index produces a re-index message, not "insufficient evidence"
  and not a silent answer from a different vector space.
"""
import subprocess
import sys
import types
import uuid

import numpy as np
import pytest

from app.core.config import Settings, get_settings, validate_settings
from app.db.session import get_session_factory
from app.ingestion.pipeline import process_document_blocking
from app.models.models import Document, DocumentChunk, User
from app.rag import providers
from app.rag.providers import (
    MAX_SIGNATURE_LENGTH,
    ProviderError,
    canonical_embedding_endpoint,
    clear_embedding_cache,
    describe_embedding_signature,
    embed_texts,
    embedding_identity,
    embedding_signature,
    endpoint_fingerprint,
    signature_fingerprint,
)
from app.rag.retrieval import incompatible_embedding_models, retrieve

from .conftest import indexed_doc, wait_indexed


@pytest.fixture(autouse=True)
def _clean_model_cache():
    clear_embedding_cache()
    yield
    clear_embedding_cache()


class FakeModel:
    instances = 0
    dims = 384

    def __init__(self, *_args, **_kwargs):
        type(self).instances += 1

    def encode(self, texts, **_kwargs):
        return np.ones((len(texts), type(self).dims), dtype=np.float32)

    def get_embedding_dimension(self):
        return type(self).dims


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    FakeModel.instances = 0
    FakeModel.dims = 384
    module = types.SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "sentence_transformers")
    monkeypatch.setattr(s, "embedding_model", "fake-mini")
    monkeypatch.setattr(s, "embedding_dimensions", 384)
    return s


def _user(email: str) -> User:
    db = get_session_factory()()
    user = db.query(User).filter(User.email == email).one_or_none()
    if user is None:
        user = User(id=uuid.uuid4().hex, email=email, password_hash="x")
        db.add(user)
        db.commit()
    uid = user.id
    db.close()
    return uid


def _add_document_with_chunk(owner_id: str, *, model: str | None, dims: int, text: str = "The office code is 4417.") -> str:
    db = get_session_factory()()
    try:
        doc = Document(
            id=uuid.uuid4().hex,
            owner_id=owner_id,
            original_filename=f"foreign-{uuid.uuid4().hex[:6]}.md",
            stored_filename=f"{uuid.uuid4().hex}.md",
            file_ext="md",
            status="indexed",
            chunk_count=1,
            embedding_model=model,
        )
        db.add(doc)
        db.commit()
        db.add(
            DocumentChunk(
                id=uuid.uuid4().hex,
                document_id=doc.id,
                owner_id=owner_id,
                chunk_index=0,
                text=text,
                embedding_json=[0.1] * dims,
                embedding_model=model,
                token_estimate=8,
            )
        )
        db.commit()
        return doc.id
    finally:
        db.close()


# ------------------------------------------------------------------ signature

def test_signature_names_provider_model_and_dimensions(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "mock")
    monkeypatch.setattr(s, "embedding_model", "mock-embed-1")
    monkeypatch.setattr(s, "embedding_dimensions", 256)
    assert embedding_signature() == "mock:mock-embed-1:256"
    monkeypatch.setattr(s, "embedding_dimensions", 384)
    assert embedding_signature().endswith(":384")


def _openai_settings(monkeypatch, base_url: str, *, dims: int = 256, model: str = "text-embedding-3-small"):
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "openai_compatible")
    monkeypatch.setattr(s, "embedding_model", model)
    monkeypatch.setattr(s, "embedding_dimensions", dims)
    monkeypatch.setattr(s, "embedding_api_key", "test-key")
    monkeypatch.setattr(s, "embedding_base_url", base_url)
    return s


def test_importing_the_app_does_not_import_torch():
    backend = str(__import__("pathlib").Path(__file__).resolve().parents[2])
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, app.rag.providers; "
                "print('sentence_transformers' in sys.modules, 'torch' in sys.modules)"
            ),
        ],
        cwd=backend,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": backend},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"


# ------------------------------------------------------------------- provider

def test_provider_loads_once_and_returns_configured_dimensions(fake_sentence_transformers):
    first = embed_texts(["alpha", "beta"])
    second = embed_texts(["gamma"])
    assert FakeModel.instances == 1
    assert [len(v) for v in first] == [384, 384]
    assert [len(v) for v in second] == [384]


def test_dimension_mismatch_is_refused(fake_sentence_transformers):
    fake_sentence_transformers.embedding_dimensions = 256
    with pytest.raises(ProviderError) as exc:
        embed_texts(["alpha"])
    message = str(exc.value)
    assert "384" in message and "EMBEDDING_DIMENSIONS" in message
    assert "re-index" in message.lower()


def test_missing_optional_package_is_an_actionable_error(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "sentence_transformers")
    monkeypatch.setattr(s, "embedding_model", "some-model")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # forces ImportError
    with pytest.raises(ProviderError) as exc:
        embed_texts(["alpha"])
    assert "sentence-transformers" in str(exc.value)
    assert "pip install" in str(exc.value)


def test_unknown_provider_is_refused(monkeypatch):
    with pytest.raises(ProviderError) as exc:
        embed_texts(["alpha"], provider="not-a-provider")
    assert "Unknown EMBEDDING_PROVIDER" in str(exc.value)


def test_production_config_accepts_local_embeddings_and_still_refuses_mock():
    base = {
        "environment": "production",
        "jwt_secret": "a" * 48,
        "database_url": "postgresql+psycopg://u:p@db:5432/db",
        "llm_provider": "openai_compatible",
        "llm_base_url": "https://example.invalid",
        "llm_api_key": "key",
        "embedding_provider": "sentence_transformers",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dimensions": 384,
    }
    validate_settings(Settings(**base))  # must not raise
    bad = dict(base, embedding_model="mock-embed-1")
    with pytest.raises(RuntimeError):
        validate_settings(Settings(**bad))


# -------------------------------------------------------- ingestion + storage

def test_ingestion_records_the_signature_everywhere(client, authed):
    doc_id, status = indexed_doc(client, authed["headers"], b"# Notes\n\nThe office code is 4417.\n")
    assert status["status"] == "indexed"
    # The API describes the identity safely (label + digest); the raw signature
    # stays in the database and in operator tooling.
    expected = signature_fingerprint(embedding_signature())
    assert status["embedding"]["state"] == "current"
    assert status["embedding"]["compatible"] is True
    assert status["embedding"]["stored"]["fingerprint"] == expected

    listed = client.get(f"/api/v1/documents/{doc_id}", headers=authed["headers"]).json()
    assert listed["embedding"]["stored"]["fingerprint"] == expected

    db = get_session_factory()()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).one()
        assert doc.embedding_model == embedding_signature()
        chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
        assert chunks and all(c.embedding_model == embedding_signature() for c in chunks)
    finally:
        db.close()


# -------------------------------------------------------------- isolation

def test_retrieval_never_compares_a_foreign_vector_space(client, authed, monkeypatch):
    s = get_settings()
    uid = _user("vector-space@example.com")
    _add_document_with_chunk(uid, model="other:model:256", dims=256)
    monkeypatch.setattr(s, "retrieval_min_score", -1.0)

    db = get_session_factory()()
    try:
        assert retrieve(db, uid, "office code") == []
        assert incompatible_embedding_models(db, uid) == ["other:model:256"]
    finally:
        db.close()


def test_same_model_with_other_dimensions_is_another_vector_space(client, monkeypatch):
    """Dimensions are part of the signature: provider+model alone is not identity.

    A model name that matches but was embedded with a different
    EMBEDDING_DIMENSIONS must be reported as needing a re-index instead of
    being dropped silently (which would read as "insufficient evidence").
    """
    s = get_settings()
    uid = _user("dimension-identity@example.com")
    _add_document_with_chunk(
        uid, model="mock:mock-embed-1:384", dims=384, text="The office code is 4417."
    )
    monkeypatch.setattr(s, "retrieval_min_score", -1.0)

    db = get_session_factory()()
    try:
        assert retrieve(db, uid, "office code") == []
        assert incompatible_embedding_models(db, uid) == ["mock:mock-embed-1:384"]
    finally:
        db.close()


def test_legacy_null_chunks_are_searchable_under_mock_only(monkeypatch):
    s = get_settings()
    uid = _user("legacy-vectors@example.com")
    _add_document_with_chunk(uid, model=None, dims=256)
    monkeypatch.setattr(s, "retrieval_min_score", -1.0)

    db = get_session_factory()()
    try:
        with monkeypatch.context() as m:
            m.setattr(s, "embedding_provider", "mock")
            m.setattr(s, "embedding_dimensions", 256)
            assert retrieve(db, uid, "office code"), "legacy vector must stay searchable under mock"
            assert incompatible_embedding_models(db, uid) == []

        with monkeypatch.context() as m:
            m.setattr(s, "embedding_provider", "sentence_transformers")
            m.setattr(s, "embedding_model", "fake-mini")
            m.setattr(s, "embedding_dimensions", 384)
            m.setattr(providers, "embed_texts", lambda texts: [[0.0] * 384 for _ in texts])
            m.setattr("app.rag.retrieval.embed_texts", lambda texts: [[0.0] * 384 for _ in texts])
            assert retrieve(db, uid, "office code") == []
            assert incompatible_embedding_models(db, uid) == ["unversioned-legacy"]
    finally:
        db.close()


def test_mismatched_vector_dimension_is_skipped_not_crashed(monkeypatch):
    s = get_settings()
    uid = _user("dims-guard@example.com")
    _add_document_with_chunk(uid, model=None, dims=128)  # 128 != configured 256
    monkeypatch.setattr(s, "retrieval_min_score", -1.0)
    monkeypatch.setattr(s, "retrieval_mode", "vector")  # isolate the vector path
    db = get_session_factory()()
    try:
        assert retrieve(db, uid, "office code") == []
    finally:
        db.close()


# ------------------------------------------------- endpoint-aware identity

def test_openai_compatible_signature_is_scoped_to_the_endpoint(monkeypatch):
    """Same provider/model/width at another endpoint is another vector space."""
    _openai_settings(monkeypatch, "https://API.OpenAI.com:443/v1/")
    first = embedding_signature()
    assert first == "v2:openai_compatible:text-embedding-3-small:256:https://api.openai.com/v1"

    # Equivalent spellings normalize to the same identity.
    for equivalent in (
        "https://api.openai.com/v1",
        "https://api.openai.com/v1//",
        "https://api.openai.com:443/v1",
        "  https://API.OPENAI.COM/v1/  ",
    ):
        monkeypatch.setattr(get_settings(), "embedding_base_url", equivalent)
        assert embedding_signature() == first, equivalent

    for different in (
        "https://gateway.internal/openai/v1",  # another service, same model
        "http://api.openai.com/v1",  # another scheme
        "https://api.openai.com:8443/v1",  # another port
        "https://api.openai.com/v2",  # another path
    ):
        monkeypatch.setattr(get_settings(), "embedding_base_url", different)
        assert embedding_signature() != first, different


def test_endpoint_identity_never_contains_credentials_or_query_tokens(monkeypatch):
    secret_url = (
        "https://gateway-user:sk-live-SUPERSECRET@embeddings.internal:8443/openai/v1/"
        "?api-version=2024-02-01&token=sk-query-SUPERSECRET#frag"
    )
    _openai_settings(monkeypatch, secret_url)
    canonical = canonical_embedding_endpoint(secret_url)
    signature = embedding_signature()

    assert canonical == "https://embeddings.internal:8443/openai/v1"
    assert signature.endswith(f":{canonical}")
    for leaked in ("SUPERSECRET", "sk-live", "sk-query", "gateway-user", "api-version", "token="):
        assert leaked not in signature
        assert leaked not in canonical
    # A malformed base URL still yields a deterministic, secret-free identity.
    bad = canonical_embedding_endpoint("not a url with token=sk-raw-SECRET")
    assert bad.startswith("unparsed:") and "SECRET" not in bad
    assert bad == canonical_embedding_endpoint("not a url with token=sk-raw-SECRET")


def test_endpoint_free_providers_keep_the_generation_one_signature(monkeypatch):
    """An upgrade must not invalidate vectors that are provably unchanged."""
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "sentence_transformers")
    monkeypatch.setattr(s, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setattr(s, "embedding_dimensions", 384)
    monkeypatch.setattr(s, "embedding_base_url", "https://ignored.example/v1")
    identity = embedding_identity()
    assert identity.version == 1 and identity.endpoint == ""
    assert embedding_signature() == "sentence_transformers:sentence-transformers/all-MiniLM-L6-v2:384"


def test_only_endpoint_aware_providers_get_the_unrecorded_marker(monkeypatch):
    """The "(endpoint unrecorded)" warning is meaningless without an endpoint.

    For the endpoint-free providers (mock, sentence_transformers) the
    provider:model:dimensions signature *is* the complete identity, so a
    matching row must be reported verbatim - labelling it as unrecorded would
    suggest a missing piece of information that does not exist.
    """
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "sentence_transformers")
    monkeypatch.setattr(s, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setattr(s, "embedding_dimensions", 384)
    stored = "sentence_transformers:sentence-transformers/all-MiniLM-L6-v2:384"
    assert describe_embedding_signature(stored) == stored

    # An endpoint-aware provider with the same spelling is genuinely missing
    # the endpoint and must be marked.
    _openai_settings(monkeypatch, "https://gateway-a.example/v1")
    assert describe_embedding_signature(
        "openai_compatible:text-embedding-3-small:256"
    ).endswith("(endpoint unrecorded)")


def test_identity_is_stable_and_fits_the_signature_column(monkeypatch):
    long_model = "model-" + "m" * 200
    _openai_settings(
        monkeypatch, "https://gateway.example/" + "p" * 200, model=long_model
    )
    signature = embedding_signature()
    assert len(signature) <= MAX_SIGNATURE_LENGTH
    assert signature.startswith("v2:openai_compatible:sha256-")
    # Deterministic, and still distinguishes a different endpoint or model.
    assert signature == embedding_signature()
    monkeypatch.setattr(get_settings(), "embedding_base_url", "https://other.example/" + "p" * 200)
    assert embedding_signature() != signature


def _seed_stored_identity(uid: str, stored: str | None, dims: int = 256) -> None:
    _add_document_with_chunk(uid, model=stored, dims=dims)


def test_endpoint_less_legacy_rows_are_reported_not_mixed(monkeypatch):
    """Generation-1 OpenAI-compatible vectors have no recorded endpoint."""
    _openai_settings(monkeypatch, "https://gateway-a.example/v1")
    uid = _user("legacy-endpoint@example.com")
    _seed_stored_identity(uid, "openai_compatible:text-embedding-3-small:256")
    monkeypatch.setattr(get_settings(), "retrieval_min_score", -1.0)
    monkeypatch.setattr("app.rag.retrieval.embed_texts", lambda texts: [[0.1] * 256 for _ in texts])

    db = get_session_factory()()
    try:
        assert retrieve(db, uid, "office code") == []
        assert incompatible_embedding_models(db, uid) == [
            "openai_compatible:text-embedding-3-small:256 (endpoint unrecorded)"
        ]
    finally:
        db.close()


def test_explicit_trust_restores_generation_one_compatibility(monkeypatch):
    s = _openai_settings(monkeypatch, "https://gateway-a.example/v1")
    monkeypatch.setattr(s, "embedding_trust_legacy_signatures", True)
    uid = _user("trusted-legacy@example.com")
    _seed_stored_identity(uid, "openai_compatible:text-embedding-3-small:256")
    monkeypatch.setattr(s, "retrieval_min_score", -1.0)
    monkeypatch.setattr("app.rag.retrieval.embed_texts", lambda texts: [[0.1] * 256 for _ in texts])

    db = get_session_factory()()
    try:
        assert retrieve(db, uid, "office code"), "trusted legacy rows must stay searchable"
        assert incompatible_embedding_models(db, uid) == []
    finally:
        db.close()


def test_vectors_from_another_endpoint_are_never_compared(monkeypatch):
    s = _openai_settings(monkeypatch, "https://gateway-b.example/v1")
    uid = _user("endpoint-switch@example.com")
    _seed_stored_identity(
        uid, "v2:openai_compatible:text-embedding-3-small:256:https://gateway-a.example/v1"
    )
    monkeypatch.setattr(s, "retrieval_min_score", -1.0)
    monkeypatch.setattr("app.rag.retrieval.embed_texts", lambda texts: [[0.1] * 256 for _ in texts])

    db = get_session_factory()()
    try:
        assert retrieve(db, uid, "office code") == []
        assert incompatible_embedding_models(db, uid) == [
            "v2:openai_compatible:text-embedding-3-small:256:https://gateway-a.example/v1"
        ]
    finally:
        db.close()


def test_endpoint_change_is_reported_and_reprocess_repairs_the_index(client, authed, monkeypatch):
    dims = 256
    s = _openai_settings(monkeypatch, "https://gateway-a.example/v1", dims=dims)
    vector = [0.05] * dims
    monkeypatch.setattr("app.ingestion.pipeline.embed_texts", lambda texts: [vector for _ in texts])
    monkeypatch.setattr("app.rag.retrieval.embed_texts", lambda texts: [vector for _ in texts])

    doc_id, status = indexed_doc(
        client, authed["headers"], b"# Notes\n\nThe office code is 4417.\n"
    )
    gateway_a = endpoint_fingerprint("https://gateway-a.example/v1")
    assert status["embedding"]["stored"]["endpoint_fingerprint"] == gateway_a
    assert "gateway-a.example" not in str(status)

    monkeypatch.setattr(s, "embedding_base_url", "https://gateway-b.example/v1/")
    body = client.post(
        "/api/v1/chat", json={"question": "What is the office code?"}, headers=authed["headers"]
    ).json()
    assert body["evidence_sufficient"] is False
    assert "different embedding model" in body["content"]
    # The owner learns that the service differs (by fingerprint), not where it is.
    assert gateway_a in body["content"]
    assert "gateway-a.example" not in body["content"]

    r = client.post(f"/api/v1/documents/{doc_id}/reprocess", headers=authed["headers"])
    assert r.status_code == 200
    repaired = wait_indexed(client, authed["headers"], doc_id)
    assert repaired["status"] == "indexed"
    assert repaired["embedding"]["stored"]["endpoint_fingerprint"] == endpoint_fingerprint(
        "https://gateway-b.example/v1"
    )

    db = get_session_factory()()
    try:
        stored = db.query(Document).filter(Document.id == doc_id).one().embedding_model
        assert stored.endswith("https://gateway-b.example/v1")
        chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
        assert chunks and all(c.embedding_model == stored for c in chunks)
    finally:
        db.close()
    body = client.post(
        "/api/v1/chat", json={"question": "What is the office code?"}, headers=authed["headers"]
    ).json()
    assert body["evidence_sufficient"] is True
    assert "4417" in body["content"]


def test_failed_reindex_keeps_the_previous_vectors_and_identity(client, authed, monkeypatch):
    """Vectors and identity metadata are written in one transaction.

    A failed rebuild must leave the *last usable* index intact: the previous
    chunks and their signature are restored, and the document keeps serving
    answers instead of being marked failed with no index at all.
    """
    doc_id, _status = indexed_doc(
        client, authed["headers"], b"# Notes\n\nThe office code is 4417.\n"
    )

    db = get_session_factory()()
    try:
        original_signature = db.query(Document).filter(Document.id == doc_id).one().embedding_model
        original_ids = {
            c.id for c in db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id)
        }
    finally:
        db.close()

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated mirror failure")

    with monkeypatch.context() as m:
        m.setattr("app.ingestion.pipeline.vector_store.write_embeddings", boom)
        process_document_blocking(doc_id, attempt=2)

    db = get_session_factory()()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).one()
        # The last usable state is kept, with the failure recorded on the row.
        assert doc.status == "indexed"
        assert doc.error_message
        # The half-finished rebuild was rolled back: the previous chunks and
        # their identity are still exactly what the old index had.
        assert doc.embedding_model == original_signature
        chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
        assert {c.id for c in chunks} == original_ids
        assert all(c.embedding_model == original_signature for c in chunks)
    finally:
        db.close()

    # The old index is still searchable, so the failure did not take the
    # document out of service.
    answer = client.post(
        "/api/v1/chat", json={"question": "What is the office code?"}, headers=authed["headers"]
    ).json()
    assert answer["evidence_sufficient"] is True
    assert "4417" in answer["content"]

    # A later successful reprocess rebuilds it.
    process_document_blocking(doc_id, attempt=3)
    db = get_session_factory()()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).one()
        assert doc.status == "indexed"
        assert doc.embedding_model == original_signature
    finally:
        db.close()


def test_chat_reports_reindex_instead_of_insufficient_evidence(client):
    email = "foreign-index@example.com"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": "Password123", "display_name": "F"})
    if r.status_code == 409:
        r = client.post("/api/v1/auth/login", json={"email": email, "password": "Password123"})
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
    uid = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    _add_document_with_chunk(uid, model="other:model:256", dims=256)

    body = client.post("/api/v1/chat", json={"question": "What is the office code?"}, headers=headers).json()
    assert body["evidence_sufficient"] is False
    assert "different embedding model" in body["content"]
    assert "Re-index" in body["content"]
    # The owner sees a provider/model/width summary, not the stored signature.
    assert "other / model (256 dims)" in body["content"]
    assert body["citations"] == []

    stream = client.post(
        "/api/v1/chat",
        json={"question": "What is the office code?", "stream": True},
        headers=headers,
    ).text
    assert "different embedding model" in stream
    assert "Re-index" in stream
