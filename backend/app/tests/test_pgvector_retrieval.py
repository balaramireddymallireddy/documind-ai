"""pgvector retrieval tests against a throwaway PostgreSQL cluster.

The cluster is created with ``initdb`` in a temporary directory, listens on a
Unix socket only (``listen_addresses = ''``, no TCP), and is removed when the
session ends. Existing development/production databases are never touched.

The module is skipped when the local PostgreSQL has no pgvector extension
installed, because the behaviour under test would then be the JSON fallback
(covered by the rest of the suite).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.models.models import Collection, Document, DocumentChunk, User, user_collection
from app.rag import vector_store
from app.rag.chunking import cosine_similarity
from app.rag.providers import embed_texts, embedding_signature
from app.rag.retrieval import incompatible_embedding_models, retrieve

from .conftest import pgvector_installed

DIMS = 256


def _make_settings(database_url: str, **overrides) -> Settings:
    base = {
        "environment": "test",
        "database_url": database_url,
        "embedding_provider": "mock",
        "embedding_dimensions": DIMS,
        "retrieval_mode": "vector",
        "retrieval_top_k": 5,
        "retrieval_min_score": 0.15,
        "vector_backend": "auto",
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(scope="module")
def engines(pg_cluster):
    """Two migrated PostgreSQL databases: with and without pgvector.

    The schema is built by ``alembic upgrade head`` (not ``create_all``) so the
    retrieval suite runs against the same schema a deployment gets.
    """
    if not pgvector_installed():
        pytest.skip("pgvector is not installed in this environment")
    for database in ("documind_vec", "documind_novec"):
        pg_cluster.create_database(database)
        result = pg_cluster.upgrade(database, "head")
        assert result.returncode == 0, result.stderr
    vec = create_engine(pg_cluster.url("documind_vec"), pool_pre_ping=True)
    novec = create_engine(pg_cluster.url("documind_novec"), pool_pre_ping=True)
    # Model a plain PostgreSQL with no pgvector: 0002 created the extension, so
    # remove it (and its additive column) to exercise the JSON fallback.
    with novec.begin() as conn:
        conn.execute(text("DROP EXTENSION vector CASCADE"))
    try:
        yield SimpleNamespace(vec=vec, novec=novec)
    finally:
        vec.dispose()
        novec.dispose()


@pytest.fixture(scope="module")
def engine(engines):
    return engines.vec


@pytest.fixture
def db_factory(engine, monkeypatch):
    """Session on the pgvector database with settings patched into the app."""

    def _make(settings: Settings):
        # providers too: the embedding identity is derived from these settings.
        for module in ("app.rag.providers", "app.rag.retrieval", "app.rag.pipeline",
                       "app.rag.vector_store", "app.ingestion.pipeline"):
            monkeypatch.setattr(f"{module}.get_settings", lambda: settings, raising=False)
        return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)()

    return _make


@pytest.fixture
def settings(engine):
    return _make_settings(str(engine.url))


@pytest.fixture
def db(db_factory, settings):
    session = db_factory(settings)
    session.execute(text("TRUNCATE users, collections, documents, document_chunks CASCADE"))
    session.commit()
    try:
        yield session
    finally:
        session.close()


# ------------------------------------------------------------------- helpers
def make_user(db, email: str) -> User:
    user = User(email=email, password_hash="x", display_name="")
    db.add(user)
    db.flush()
    return user


def make_document(db, user: User, name: str, status: str = "indexed") -> Document:
    doc = Document(
        owner_id=user.id,
        original_filename=name,
        stored_filename=f"{uuid.uuid4().hex}.md",
        content_type="text/markdown",
        file_ext="md",
        status=status,
    )
    db.add(doc)
    db.flush()
    return doc


def add_chunks(db, doc: Document, texts: list[str], vectors: list[list[float]] | None = None):
    """Insert chunks through the same dual-write path ingestion uses."""
    vectors = vectors or embed_texts(texts)
    rows = []
    for i, (body, vec) in enumerate(zip(texts, vectors)):
        chunk_id = uuid.uuid4().hex
        db.add(
            DocumentChunk(
                id=chunk_id,
                document_id=doc.id,
                owner_id=doc.owner_id,
                chunk_index=i,
                text=body,
                page_number=1,
                section="",
                embedding_json=vec,
                token_estimate=max(len(body) // 4, 1),
            )
        )
        rows.append((chunk_id, vec))
    db.flush()
    written = vector_store.write_embeddings(db, rows)
    db.commit()
    return rows, written


def unit(dims: int, index: int) -> list[float]:
    vec = [0.0] * dims
    vec[index] = 1.0
    return vec


def patched_query_vector(monkeypatch, vector: list[float]) -> None:
    monkeypatch.setattr("app.rag.retrieval.embed_texts", lambda texts: [vector for _ in texts])


# --------------------------------------------------------------------- tests
def test_backend_is_pgvector_and_mirror_is_written(db, settings):
    user = make_user(db, "vec-basic@example.com")
    doc = make_document(db, user, "basic.md")
    _, written = add_chunks(db, doc, ["Mars has two moons, Phobos and Deimos."])
    assert written == 1
    assert vector_store.active_backend(db) == "pgvector"
    stored = db.execute(
        text("SELECT embedding IS NOT NULL, vector_dims(embedding) FROM document_chunks")
    ).one()
    assert stored[0] is True and stored[1] == DIMS


def test_similarity_matches_python_cosine(db, settings):
    user = make_user(db, "vec-scores@example.com")
    doc = make_document(db, user, "scores.md")
    texts = [
        "The total budget for Project Aurora is 417,250 pounds.",
        "The canteen will switch to oat milk on Monday.",
        "Project Aurora staffing grew by two engineers in September.",
    ]
    rows, _ = add_chunks(db, doc, texts)
    query = "What is the total budget for Project Aurora?"
    qvec = embed_texts([query])[0]

    results = retrieve(db, user.id, query, exact=True)
    assert results, "pgvector returned no candidates"
    by_id = {c["chunk_id"]: c["similarity"] for c in results}
    first_id, first_vec = rows[0]
    assert by_id[first_id] == pytest.approx(cosine_similarity(qvec, first_vec), abs=1e-4)
    # Ordering is descending similarity.
    sims = [c["similarity"] for c in results]
    assert sims == sorted(sims, reverse=True)


def test_ranking_and_min_score_filter(db, settings, monkeypatch):
    user = make_user(db, "vec-rank@example.com")
    doc = make_document(db, user, "rank.md")
    add_chunks(
        db,
        doc,
        ["exactly on topic", "half on topic", "unrelated"],
        vectors=[unit(DIMS, 0), [0.6, 0.8] + [0.0] * (DIMS - 2), unit(DIMS, 1)],
    )
    patched_query_vector(monkeypatch, unit(DIMS, 0))

    results = retrieve(db, user.id, "anything", exact=True)
    texts = [
        db.execute(
            text("SELECT text FROM document_chunks WHERE id = :id"), {"id": c["chunk_id"]}
        ).scalar()
        for c in results
    ]
    assert texts[:2] == ["exactly on topic", "half on topic"]
    assert "unrelated" not in texts, "chunks below RETRIEVAL_MIN_SCORE must be dropped"
    assert results[0]["similarity"] == pytest.approx(1.0, abs=1e-4)
    assert results[1]["similarity"] == pytest.approx(0.6, abs=1e-4)


def test_empty_corpus_returns_no_candidates(db, settings):
    user = make_user(db, "vec-empty@example.com")
    assert retrieve(db, user.id, "anything at all") == []


def test_document_and_collection_filters(db, settings):
    user = make_user(db, "vec-filters@example.com")
    alpha = make_document(db, user, "alpha.md")
    beta = make_document(db, user, "beta.md")
    add_chunks(db, alpha, ["Alpha memo: tariff is 112 pounds per ton."])
    add_chunks(db, beta, ["Beta memo: tariff is 265 pounds per ton."])

    only_alpha = retrieve(db, user.id, "tariff", document_ids=[alpha.id], exact=True)
    assert only_alpha and all(c["document_id"] == alpha.id for c in only_alpha)

    collection = Collection(owner_id=user.id, name="beta-only")
    db.add(collection)
    db.flush()
    db.execute(
        user_collection.insert().values(document_id=beta.id, collection_id=collection.id)
    )
    db.commit()
    scoped = retrieve(db, user.id, "tariff", collection_ids=[collection.id], exact=True)
    assert scoped and all(c["document_id"] == beta.id for c in scoped)

    # Both filters intersect: alpha document ∩ beta collection = nothing.
    assert retrieve(
        db, user.id, "tariff", collection_ids=[collection.id],
        document_ids=[alpha.id], exact=True,
    ) == []


def test_non_indexed_documents_are_excluded(db, settings):
    user = make_user(db, "vec-status@example.com")
    pending = make_document(db, user, "pending.md", status="uploaded")
    add_chunks(db, pending, ["Only pending content about the Aurora budget."])
    assert retrieve(db, user.id, "Aurora budget") == []


def test_cross_user_isolation(db, settings):
    alice = make_user(db, "vec-alice@example.com")
    bob = make_user(db, "vec-bob@example.com")
    bob_doc = make_document(db, bob, "bob-secret.md")
    add_chunks(db, bob_doc, ["Bob's secret budget is 99 barrels."])
    alice_doc = make_document(db, alice, "alice.md")
    add_chunks(db, alice_doc, ["Alice's budget is 12 barrels."])

    results = retrieve(db, alice.id, "secret budget barrels", exact=True)
    assert results
    assert all(c["document_id"] != bob_doc.id for c in results)
    assert retrieve(db, alice.id, "budget", document_ids=[bob_doc.id], exact=True) == []


def test_parity_with_json_backend(db, settings, monkeypatch):
    user = make_user(db, "vec-parity@example.com")
    doc = make_document(db, user, "parity.md")
    add_chunks(db, doc, [
        "Project Aurora budget approved: 417,250 pounds.",
        "Office fern watering happens twice a week.",
        "Telemetry vendor migration may slip one sprint.",
    ])
    query = "total budget for Aurora"

    monkeypatch.setattr(settings, "vector_backend", "pgvector")
    pg = retrieve(db, user.id, query, exact=True)
    monkeypatch.setattr(settings, "vector_backend", "json")
    js = retrieve(db, user.id, query)

    assert [c["chunk_id"] for c in pg] == [c["chunk_id"] for c in js]
    for a, b in zip(pg, js):
        assert a["similarity"] == pytest.approx(b["similarity"], abs=1e-4)


def test_hybrid_mode_parity(db, settings, monkeypatch):
    user = make_user(db, "vec-hybrid@example.com")
    doc = make_document(db, user, "hybrid.md")
    add_chunks(db, doc, [
        "Quarterly status. The total budget for Project Aurora is 417,250 pounds.",
        "Office bulletin: the projector in room 4B is being replaced.",
    ])
    query = "Project Aurora budget"
    monkeypatch.setattr(settings, "retrieval_mode", "hybrid")

    monkeypatch.setattr(settings, "vector_backend", "pgvector")
    pg = retrieve(db, user.id, query)
    monkeypatch.setattr(settings, "vector_backend", "json")
    js = retrieve(db, user.id, query)

    assert pg, "hybrid pgvector retrieval returned nothing"
    assert [c["chunk_id"] for c in pg] == [c["chunk_id"] for c in js]
    top_text = db.execute(
        text("SELECT text FROM document_chunks WHERE id = :id"), {"id": pg[0]["chunk_id"]}
    ).scalar()
    assert "417,250" in top_text


def test_hnsw_index_exists_and_is_used(db, settings, engine):
    index = db.execute(
        text(
            "SELECT indexdef FROM pg_indexes "
            "WHERE tablename = 'document_chunks' AND indexname = :name"
        ),
        {"name": vector_store.HNSW_INDEX_NAME},
    ).scalar()
    assert index and "hnsw" in index.lower() and "vector_cosine_ops" in index

    # Force the planner off sequential scans so the plan must use the index.
    with engine.connect() as conn:
        conn.execute(text("SET LOCAL enable_seqscan = off"))
        plan = "\n".join(
            row[0]
            for row in conn.execute(
                text(
                    "EXPLAIN SELECT id FROM document_chunks "
                    "WHERE embedding IS NOT NULL "
                    "ORDER BY embedding <=> CAST(:q AS vector) LIMIT 5"
                ),
                {"q": vector_store.to_vector_literal(unit(DIMS, 0))},
            )
        )
    assert vector_store.HNSW_INDEX_NAME in plan, plan


def test_backfill_expression_used_by_migration_roundtrips(db, settings):
    user = make_user(db, "vec-backfill@example.com")
    doc = make_document(db, user, "backfill.md")
    rows, _ = add_chunks(db, doc, ["Backfill target sentence about 417,250 pounds."])
    chunk_id, vector = rows[0]
    # Same expression as 0002_pgvector_embeddings.upgrade().
    db.execute(
        text("UPDATE document_chunks SET embedding = NULL WHERE id = :id"), {"id": chunk_id}
    )
    db.execute(
        text(
            "UPDATE document_chunks SET embedding = CAST(embedding_json AS text)::vector "
            "WHERE embedding IS NULL AND embedding_json IS NOT NULL"
        )
    )
    db.commit()
    backfilled = db.execute(
        text("SELECT embedding IS NOT NULL FROM document_chunks WHERE id = :id"),
        {"id": chunk_id},
    ).scalar()
    assert backfilled
    qvec = embed_texts(["backfill target sentence"])[0]
    results = retrieve(db, user.id, "backfill target sentence")
    assert results and results[0]["chunk_id"] == chunk_id
    assert results[0]["similarity"] == pytest.approx(cosine_similarity(qvec, vector), abs=1e-4)


def test_json_fallback_when_extension_missing(engines, monkeypatch):
    """A database without pgvector keeps working through the JSON path."""
    engine = engines.novec
    settings = _make_settings(str(engine.url), vector_backend="pgvector")
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    session = factory()
    for module in ("app.rag.providers", "app.rag.retrieval", "app.rag.pipeline",
                   "app.rag.vector_store", "app.ingestion.pipeline"):
        monkeypatch.setattr(f"{module}.get_settings", lambda: settings, raising=False)
    try:
        session.execute(text("TRUNCATE users, collections, documents, document_chunks CASCADE"))
        session.commit()
        user = make_user(session, "vec-fallback@example.com")
        doc = make_document(session, user, "fallback.md")
        _, written = add_chunks(session, doc, ["Fallback path still finds the 417,250 figure."])
        assert written == 0, "must not attempt a pgvector write without the extension"
        assert vector_store.active_backend(session) == "json"
        results = retrieve(session, user.id, "417,250 figure")
        assert results and results[0]["document_id"] == doc.id
        # The mirror column does not exist, so JSON remains authoritative.
        assert session.execute(
            text("SELECT embedding_json IS NOT NULL FROM document_chunks")
        ).scalar()
    finally:
        session.close()


def test_answer_question_parity_between_backends(db, settings, monkeypatch):
    from app.rag.pipeline import answer_question

    user = make_user(db, "vec-answer@example.com")
    doc = make_document(db, user, "aurora.md")
    add_chunks(db, doc, [
        (
            "Project Aurora. The total budget approved is 417,250 pounds. "
            "Two engineers joined in September."
        ),
        "Office bulletin: the projector in room 4B is being replaced.",
    ])
    question = "What is the total budget for Project Aurora?"

    monkeypatch.setattr(settings, "vector_backend", "pgvector")
    pg = answer_question(db, user.id, question, document_ids=[doc.id])

    monkeypatch.setattr(settings, "vector_backend", "json")
    js = answer_question(db, user.id, question, document_ids=[doc.id])

    assert pg.evidence_sufficient and js.evidence_sufficient
    assert "417,250" in pg.answer and "417,250" in js.answer
    assert [p["chunk_id"] for p in pg.passages] == [p["chunk_id"] for p in js.passages]
    assert [c["chunk_id"] for c in pg.citations] == [c["chunk_id"] for c in js.citations]
    assert pg.answer == js.answer
    assert pg.retriever_mode == js.retriever_mode


def test_runtime_query_failure_falls_back_to_json(db, settings, monkeypatch):
    """A failing SQL ranking call must not fail the request or poison the session."""
    user = make_user(db, "vec-failover@example.com")
    doc = make_document(db, user, "failover.md")
    add_chunks(db, doc, ["Failover target: the tariff is 112 pounds per ton."])
    query = "tariff per ton"

    monkeypatch.setattr(settings, "vector_backend", "json")
    expected = retrieve(db, user.id, query)
    monkeypatch.setattr(settings, "vector_backend", "pgvector")

    def boom(*args, **kwargs):
        raise RuntimeError("simulated pgvector failure")

    monkeypatch.setattr("app.rag.retrieval._pgvector_candidates", boom)
    try:
        results = retrieve(db, user.id, query)
        assert [c["chunk_id"] for c in results] == [c["chunk_id"] for c in expected]
        # The savepoint kept the session usable for the JSON query and beyond.
        assert db.execute(text("SELECT 1")).scalar() == 1
    finally:
        monkeypatch.undo()
        vector_store.pgvector_available(db, refresh=True)


def test_sql_ranking_honours_embedding_signature(db, settings, monkeypatch):
    """SQL ranking must never compare vectors from another vector space.

    The JSON path is covered elsewhere; this exercises the ``model_clause`` of
    the pgvector query, which is the branch a real deployment uses. Chunks are
    seeded with an explicit signature because ingestion always writes one.
    """
    user = make_user(db, "vec-identity@example.com")
    doc = make_document(db, user, "identity.md")
    rows, _ = add_chunks(
        db,
        doc,
        ["current space", "unversioned legacy", "foreign space"],
        vectors=[unit(DIMS, 0), unit(DIMS, 1), unit(DIMS, 0)],
    )
    current_id, legacy_id, foreign_id = (row[0] for row in rows)
    signature = embedding_signature()
    db.execute(
        text("UPDATE document_chunks SET embedding_model = :sig WHERE id = :id"),
        {"sig": signature, "id": current_id},
    )
    # legacy_id keeps NULL (a chunk written before signatures existed).
    db.execute(
        text("UPDATE document_chunks SET embedding_model = 'other:model:256' WHERE id = :id"),
        {"id": foreign_id},
    )
    db.commit()
    patched_query_vector(monkeypatch, unit(DIMS, 0))
    monkeypatch.setattr(settings, "retrieval_min_score", -1.0)

    assert vector_store.active_backend(db) == "pgvector"
    pg = [c["chunk_id"] for c in retrieve(db, user.id, "anything", exact=True)]
    # The foreign vector is an exact match for the query but must not appear;
    # the legacy NULL chunk stays searchable under the mock provider.
    assert pg == [current_id, legacy_id]

    monkeypatch.setattr(settings, "vector_backend", "json")
    js = [c["chunk_id"] for c in retrieve(db, user.id, "anything")]
    assert js == pg, "JSON and pgvector must apply the same identity filter"
    assert incompatible_embedding_models(db, user.id) == ["other:model:256"]


def test_sql_identity_filter_distinguishes_endpoints(db, settings, monkeypatch):
    """The same model and width at two endpoints are two vector spaces.

    The JSON path is covered elsewhere; this exercises the endpoint-aware
    ``model_clause`` of the pgvector query and proves both backends agree.
    """
    from app.rag.providers import embedding_signature

    user = make_user(db, "vec-endpoints@example.com")
    doc = make_document(db, user, "endpoints.md")
    rows, _ = add_chunks(
        db,
        doc,
        ["gateway a copy", "gateway b copy"],
        vectors=[unit(DIMS, 0), unit(DIMS, 0)],
    )
    monkeypatch.setattr(settings, "embedding_provider", "openai_compatible")
    monkeypatch.setattr(settings, "embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "embedding_api_key", "test-key")
    monkeypatch.setattr(settings, "embedding_base_url", "https://a.example/v1")
    signature_a = embedding_signature()
    monkeypatch.setattr(settings, "embedding_base_url", "https://b.example/v1/")
    signature_b = embedding_signature()
    assert signature_a != signature_b
    # Back to endpoint A: that is the space the application is configured for.
    monkeypatch.setattr(settings, "embedding_base_url", "https://a.example/v1")

    a_id, b_id = (row[0] for row in rows)
    for sig, chunk_id in ((signature_a, a_id), (signature_b, b_id)):
        db.execute(
            text("UPDATE document_chunks SET embedding_model = :sig WHERE id = :id"),
            {"sig": sig, "id": chunk_id},
        )
    db.commit()
    patched_query_vector(monkeypatch, unit(DIMS, 0))
    monkeypatch.setattr(settings, "retrieval_min_score", -1.0)

    assert vector_store.active_backend(db) == "pgvector"
    pg = [c["chunk_id"] for c in retrieve(db, user.id, "anything", exact=True)]
    assert pg == [a_id], "an exact-match vector from another endpoint must be excluded"

    monkeypatch.setattr(settings, "vector_backend", "json")
    js = [c["chunk_id"] for c in retrieve(db, user.id, "anything")]
    assert js == pg, "JSON and pgvector must apply the same endpoint rule"
    assert incompatible_embedding_models(db, user.id) == [signature_b]


def test_sql_accepts_explicitly_trusted_legacy_signature(db, settings, monkeypatch):
    """The opt-in legacy identity expands the SQL IN list without changing rows."""
    from app.rag.providers import embedding_identity

    user = make_user(db, "vec-trusted-legacy@example.com")
    doc = make_document(db, user, "trusted-legacy.md")
    rows, _ = add_chunks(db, doc, ["legacy copy"], vectors=[unit(DIMS, 0)])
    chunk_id = rows[0][0]
    monkeypatch.setattr(settings, "embedding_provider", "openai_compatible")
    monkeypatch.setattr(settings, "embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "embedding_api_key", "test-key")
    monkeypatch.setattr(settings, "embedding_base_url", "https://a.example/v1")
    legacy = embedding_identity().legacy_signature
    assert legacy == "openai_compatible:text-embedding-3-small:256"
    db.execute(
        text("UPDATE document_chunks SET embedding_model = :sig WHERE id = :id"),
        {"sig": legacy, "id": chunk_id},
    )
    db.commit()
    patched_query_vector(monkeypatch, unit(DIMS, 0))
    monkeypatch.setattr(settings, "retrieval_min_score", -1.0)

    assert retrieve(db, user.id, "anything", exact=True) == []
    monkeypatch.setattr(settings, "embedding_trust_legacy_signatures", True)
    assert [c["chunk_id"] for c in retrieve(db, user.id, "anything", exact=True)] == [chunk_id]
    assert incompatible_embedding_models(db, user.id) == []


def test_dimension_mismatch_uses_json(db, settings, engine, monkeypatch):
    """A column sized for another embedding model must not receive queries.

    The application still embeds at DIMS; only the pgvector column was built at
    another width (the deployment that needs a deliberate index rebuild). The
    probe must refuse it and the JSON path must keep ranking the existing rows.
    """
    user = make_user(db, "vec-dims@example.com")
    doc = make_document(db, user, "dims.md")
    add_chunks(db, doc, ["Dims check: the tariff is 265 pounds per ton."])

    wrong_width = _make_settings(str(engine.url), embedding_dimensions=DIMS * 2)
    monkeypatch.setattr("app.rag.vector_store.get_settings", lambda: wrong_width)
    try:
        assert vector_store.pgvector_available(db, refresh=True) is False
        assert vector_store.active_backend(db) == "json"
        results = retrieve(db, user.id, "tariff per ton")
        assert results and results[0]["document_id"] == doc.id
    finally:
        monkeypatch.undo()
        assert vector_store.pgvector_available(db, refresh=True) is True
