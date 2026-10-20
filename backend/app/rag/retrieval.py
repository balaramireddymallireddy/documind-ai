"""Retrieval: vector (+ optional hybrid full-text) search, ownership enforced in SQL."""
from typing import Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.models.models import Collection, Document, DocumentChunk, user_collection
from app.rag.chunking import cosine_similarity, rrf_fuse
from app.rag.providers import ProviderError, embed_texts


def _norm_query_tokens(q: str) -> list[str]:
    import re

    return [t for t in re.sub(r"[^a-z0-9 ]", " ", (q or "").lower()).split() if len(t) > 2][:12]


def retrieve(
    db: DBSession,
    user_id: str,
    query: str,
    collection_ids: Optional[list[str]] = None,
    document_ids: Optional[list[str]] = None,
    top_k: Optional[int] = None,
) -> list[dict]:
    """Return candidates: [{chunk_id, document_id, similarity, ...}]. Sorted best first."""
    s = get_settings()
    top_k = top_k or s.retrieval_top_k
    min_score = s.retrieval_min_score

    try:
        qvec = embed_texts([query])[0]
    except ProviderError:
        raise

    # Ownership enforced in SQL: only this user's chunks, only documents that
    # are indexed, optionally restricted to specific docs/collections.
    scope_ids = None
    if collection_ids:
        cols = db.query(Collection).filter(Collection.owner_id == user_id, Collection.id.in_(collection_ids)).all()
        pairs = (
            db.query(user_collection.c.document_id)
            .filter(user_collection.c.collection_id.in_([c.id for c in cols]))
            .distinct()
            .all()
        )
        scope_ids = [p[0] for p in pairs] or ["__none__"]

    base_q = db.query(DocumentChunk).filter(
        DocumentChunk.owner_id == user_id,
        Document.id == DocumentChunk.document_id,
        Document.status == "indexed",
    )
    if scope_ids is not None:
        base_q = base_q.filter(Document.id.in_(scope_ids))
    if document_ids:
        docs = (
            db.query(Document)
            .filter(Document.owner_id == user_id, Document.id.in_(document_ids))
            .all()
        )
        allowed = [d.id for d in docs] or ["__none__"]
        base_q = base_q.filter(Document.id.in_(allowed))

    vec_rows = base_q.all()
    scored = []
    for row in vec_rows:
        sim = cosine_similarity(qvec, row.embedding_json) if row.embedding_json else 0.0
        if sim >= min_score:
            scored.append({"chunk_id": row.id, "document_id": row.document_id, "similarity": sim})
    scored.sort(key=lambda c: -c["similarity"])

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
