"""Retrieval: vector (+ optional hybrid full-text) search, ownership enforced in SQL.

Two vector backends share the same scoping (owner, indexed status, document /
collection filters) and the same candidate shape:

* ``pgvector``: ranks in PostgreSQL with ``ORDER BY embedding <=> :qvec`` over an
  HNSW index; only the top candidates are transferred.
* ``json``: loads the in-scope chunks and computes cosine similarity in Python
  (SQLite/dev, or any PostgreSQL where the extension is unavailable).

Both produce ``[{chunk_id, document_id, similarity}]`` sorted best-first, so the
hybrid RRF stage and every API response are identical either way.
"""
import logging

from sqlalchemy import bindparam, or_, text
from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.models.models import Collection, Document, DocumentChunk, user_collection
from app.rag import vector_store
from app.rag.chunking import cosine_similarity, rrf_fuse
from app.rag.providers import (
    accepted_embedding_signatures,
    describe_embedding_signature,
    embed_texts,
    legacy_null_identity_compatible,
)

logger = logging.getLogger("documind.retrieval")


def _norm_query_tokens(q: str) -> list[str]:
    import re

    return [t for t in re.sub(r"[^a-z0-9 ]", " ", (q or "").lower()).split() if len(t) > 2][:12]


def _scope_document_ids(
    db: DBSession,
    user_id: str,
    collection_ids: list[str] | None,
    document_ids: list[str] | None,
) -> list[str] | None:
    """Resolve collection/document filters to an id allow-list (never cross-user).

    Returns None when no filter was requested. Both filters applied together
    intersect, matching the previous SQL behaviour.
    """
    allowed: set[str] | None = None
    if collection_ids:
        cols = (
            db.query(Collection)
            .filter(Collection.owner_id == user_id, Collection.id.in_(collection_ids))
            .all()
        )
        pairs = (
            db.query(user_collection.c.document_id)
            .filter(user_collection.c.collection_id.in_([c.id for c in cols]))
            .distinct()
            .all()
        )
        allowed = {p[0] for p in pairs}
    if document_ids:
        docs = (
            db.query(Document)
            .filter(Document.owner_id == user_id, Document.id.in_(document_ids))
            .all()
        )
        allowed = ({d.id for d in docs} if allowed is None else allowed & {d.id for d in docs})
    if allowed is None:
        return None
    return sorted(allowed) or ["__none__"]


def _identity_condition(signatures: list[str]):
    """SQL condition selecting only the accepted vector spaces.

    ``signatures`` is normally the single configured identity; the list exists
    so an operator can explicitly trust endpoint-less legacy rows. Unversioned
    (``NULL``) rows are included only under the mock provider, which is the
    only embedder that ever wrote them.
    """
    cond = DocumentChunk.embedding_model.in_(signatures)
    if legacy_null_identity_compatible():
        cond = or_(cond, DocumentChunk.embedding_model.is_(None))
    return cond


def _scoped_chunks(db: DBSession, user_id: str, scope: list[str] | None, signatures: list[str] | None = None):
    """Ownership + indexed-status + allow-list + vector-space filter.

    The vector-space filter is what makes a provider/model/endpoint switch
    safe: chunks embedded in another space are never candidates, so their
    vectors are never compared with the current query vector.
    """
    q = db.query(DocumentChunk).filter(
        DocumentChunk.owner_id == user_id,
        Document.id == DocumentChunk.document_id,
        Document.status == "indexed",
    )
    if scope is not None:
        q = q.filter(Document.id.in_(scope))
    if signatures:
        q = q.filter(_identity_condition(signatures))
    return q


def _json_candidates(q, query_vector: list[float], min_score: float) -> list[dict]:
    """Portable path: cosine in Python over every in-scope chunk."""
    scored = []
    dims = len(query_vector)
    for row in q.all():
        # A stored vector of another dimension cannot be compared at all; the
        # identity filter normally prevents this, the guard covers legacy rows.
        if not row.embedding_json or len(row.embedding_json) != dims:
            continue
        sim = cosine_similarity(query_vector, row.embedding_json)
        if sim >= min_score:
            scored.append({"chunk_id": row.id, "document_id": row.document_id, "similarity": sim})
    scored.sort(key=lambda c: -c["similarity"])
    return scored


_PGVECTOR_SQL = """
    SELECT dc.id AS chunk_id,
           dc.document_id AS document_id,
           1 - (dc.embedding <=> CAST(:qvec AS vector)) AS similarity
    FROM document_chunks dc
    JOIN documents d ON d.id = dc.document_id
    WHERE dc.owner_id = :uid
      AND d.status = 'indexed'
      AND dc.embedding IS NOT NULL
      {scope_clause}
      {model_clause}
      AND 1 - (dc.embedding <=> CAST(:qvec AS vector)) >= :min_score
    ORDER BY dc.embedding <=> CAST(:qvec AS vector)
    LIMIT :limit
"""


def _pgvector_candidates(
    db: DBSession,
    user_id: str,
    scope: list[str] | None,
    query_vector: list[float],
    min_score: float,
    limit: int,
    signatures: list[str],
    exact: bool = False,
) -> list[dict]:
    """SQL path: cosine-distance ranking inside PostgreSQL.

    ``exact`` disables index scans for this transaction so the order equals the
    Python cosine order; tests use it to prove pgvector/JSON parity.
    """
    if exact:
        db.execute(text("SET LOCAL enable_indexscan = off"))
        db.execute(text("SET LOCAL enable_bitmapscan = off"))
    # Same identity rule as the JSON path: only accepted signatures (plus
    # legacy NULL rows under the mock provider) may be compared.
    null_clause = " OR dc.embedding_model IS NULL" if legacy_null_identity_compatible() else ""
    model_clause = f"AND (dc.embedding_model IN :sigs{null_clause})"
    sql = _PGVECTOR_SQL.format(
        scope_clause="AND d.id IN :scope" if scope is not None else "",
        model_clause=model_clause,
    )
    stmt = text(sql)
    if scope is not None:
        stmt = stmt.bindparams(bindparam("scope", expanding=True))
    stmt = stmt.bindparams(bindparam("sigs", expanding=True))
    params = {
        "uid": user_id,
        "qvec": vector_store.to_vector_literal(query_vector),
        "min_score": float(min_score),
        "limit": int(limit),
        "sigs": list(signatures),
    }
    if scope is not None:
        params["scope"] = list(scope)
    rows = db.execute(stmt, params).all()
    out = []
    for chunk_id, document_id, similarity in rows:
        sim = vector_store.scrub_score(similarity)
        if sim >= min_score:
            out.append({"chunk_id": chunk_id, "document_id": document_id, "similarity": sim})
    return out


def retrieve(
    db: DBSession,
    user_id: str,
    query: str,
    collection_ids: list[str] | None = None,
    document_ids: list[str] | None = None,
    top_k: int | None = None,
    exact: bool = False,
) -> list[dict]:
    """Return candidates: [{chunk_id, document_id, similarity, ...}]. Sorted best first."""
    s = get_settings()
    top_k = top_k or s.retrieval_top_k
    min_score = s.retrieval_min_score

    qvec = embed_texts([query])[0]
    signatures = accepted_embedding_signatures()

    # Ownership enforced in SQL: only this user's chunks, only documents that
    # are indexed, and only chunks embedded in the current vector space.
    scope = _scope_document_ids(db, user_id, collection_ids, document_ids)
    base_q = _scoped_chunks(db, user_id, scope, signatures)

    backend = vector_store.active_backend(db)
    if backend == "pgvector":
        # Hybrid needs a wider candidate pool before RRF; vector-only only needs
        # the requested number of rows.
        pool = top_k if s.retrieval_mode != "hybrid" else max(
            top_k * 4, int(s.vector_candidate_limit)
        )
        try:
            # Savepoint: a failed SQL query (dimension mismatch, revoked
            # privilege, dropped index) must not poison the caller's transaction.
            with db.begin_nested():
                scored = _pgvector_candidates(
                    db, user_id, scope, qvec, min_score, pool, signatures, exact=exact
                )
        except Exception:
            logger.warning(
                "pgvector ranking failed; falling back to JSON embeddings for this query",
                exc_info=True,
            )
            vector_store.mark_unavailable(db)
            scored = _json_candidates(base_q, qvec, min_score)
    else:
        scored = _json_candidates(base_q, qvec, min_score)

    if s.retrieval_mode != "hybrid":
        return scored[:top_k]

    # Hybrid: Postgres full-text or portable LIKE-based lexical fallback,
    # fused with RRF.
    tokens = _norm_query_tokens(query)
    lex_q = base_q
    if tokens:
        lex_con = or_(*[DocumentChunk.text.ilike(f"%{t}%") for t in tokens])
        lex_q = lex_q.filter(lex_con)
    # Rank lexical candidates by how many query tokens each chunk contains
    # (SQL LIKE pre-filters, Python ranks). Selection must be relevance-ordered,
    # not insertion-ordered, or small older documents lose their answer chunks
    # before fusion.
    lex_rows = lex_q.limit(5000).all()

    lex_scored = []
    for c in lex_rows:
        low = c.text.lower()
        n = sum(1 for tt in tokens if tt in low)
        lex_scored.append((n, c))
    lex_scored.sort(key=lambda pair: -pair[0])
    lexical_ids = [c.id for _, c in lex_scored[: top_k * 2] if _ > 0]

    cands = {c["chunk_id"]: c for c in scored}
    fused_ids = rrf_fuse([c["chunk_id"] for c in scored], lexical_ids)
    fused = [cands[cid] for cid in fused_ids if cid in cands]
    for cid in fused_ids:
        if cid not in cands:
            row = db.query(DocumentChunk).filter(DocumentChunk.id == cid).first()
            if row:
                fused.append({"chunk_id": row.id, "document_id": row.document_id, "similarity": 0.0})
    return fused[:top_k]


def stored_embedding_signatures(
    db: DBSession,
    user_id: str,
    collection_ids: list[str] | None = None,
    document_ids: list[str] | None = None,
) -> set[str | None]:
    """Vector-space signatures present in this user's indexed chunks."""
    scope = _scope_document_ids(db, user_id, collection_ids, document_ids)
    q = (
        db.query(DocumentChunk.embedding_model)
        .join(Document, Document.id == DocumentChunk.document_id)
        .filter(DocumentChunk.owner_id == user_id, Document.status == "indexed")
    )
    if scope is not None:
        q = q.filter(Document.id.in_(scope))
    return {row[0] for row in q.distinct().all()}


def incompatible_embedding_models(
    db: DBSession,
    user_id: str,
    collection_ids: list[str] | None = None,
    document_ids: list[str] | None = None,
) -> list[str]:
    """Stored signatures that cannot be searched with the current identity.

    Empty when every indexed chunk belongs to the configured vector space
    (including legacy unversioned rows under the mock provider). Each label is
    explicit and secret-free: a generation-1 OpenAI-compatible signature whose
    endpoint was never recorded is reported as ``(endpoint unrecorded)``, which
    tells the operator to re-index rather than guessing that the vectors match.
    """
    current = set(accepted_embedding_signatures())
    stored = stored_embedding_signatures(db, user_id, collection_ids, document_ids)
    legacy_ok = legacy_null_identity_compatible()
    bad = {
        model
        for model in stored
        if model not in current and not (model is None and legacy_ok)
    }
    return sorted(describe_embedding_signature(model) for model in bad)
