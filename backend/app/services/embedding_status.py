"""Operational status of the embedding layer and of the stored index.

Everything reported here is safe to show to an operator: provider names, model
names, dimensions, vector-space signatures and aggregate counts. Credentials,
API keys, file names and document text never appear in this module's output.

Two questions are answered separately, because they have different costs:

* *Can the provider produce vectors?* ``model_available`` is a cheap,
  filesystem-only check (is the weight file in the local cache?). It never
  loads the model, so it is safe on a request path.
* *Does the configured model actually load?* ``model_loaded`` reports whether
  the model is loaded in this process; a full load check is available through
  ``app.rag.providers.check_embedding_provider_ready`` and is used by the
  re-index CLI before it touches any document.

The module also tolerates a database that does not have the embedding-identity
columns yet (migration ``0004_embedding_identity`` not applied): it reports
the gap instead of failing with an opaque SQL error.
"""
from __future__ import annotations

from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.ingestion.reindex import (
    STATE_CURRENT,
    STATE_FAILED,
    STATE_PENDING,
    STATE_PROCESSING,
    STATE_STALE,
    signature_is_current,
)
from app.models.models import Document
from app.rag.providers import (
    embedding_identity,
    embedding_weights_available,
    safe_embedding_label,
    safe_signature_label,
    signature_fingerprint,
)
from app.services.schema_check import (
    missing_embedding_identity_columns,
    migration_required_message,
)


def embedding_identity_status() -> dict:
    """Who is the active embedder, and in which vector space?

    Deliberately free of the raw signature: for ``openai_compatible`` it
    contains the gateway URL, which is deployment topology. ``label`` is the
    provider/model/width summary and ``fingerprint`` a stable digest, so two
    spaces stay distinguishable without disclosing where they are served.
    """
    s = get_settings()
    identity = embedding_identity()
    available, detail = embedding_weights_available()
    return {
        "provider": identity.provider,
        "model": s.embedding_model,
        "dimensions": int(s.embedding_dimensions),
        "label": safe_embedding_label(identity.provider, s.embedding_model, s.embedding_dimensions),
        "fingerprint": signature_fingerprint(identity.signature),
        "model_available": available,
        "model_detail": detail,
        "is_mock": identity.provider == "mock",
    }


def _schema_state(db: DBSession) -> tuple[list[str], bool]:
    """The missing embedding-identity columns and whether the schema is ready."""
    missing = missing_embedding_identity_columns(db.get_bind())
    return missing, not missing


def corpus_index_status(db: DBSession, owner_id: str | None = None) -> dict:
    """Counts of documents per index state, plus the documents to re-index.

    ``owner_id`` restricts the counts to one user's documents; the deployment
    wide view (owner_id=None) is what the readiness probe reports. Only
    counts and vector-space signatures are returned - never file names or
    content.

    When the ``documents.embedding_model`` column does not exist yet (the
    migration has not been applied), every row is an unversioned legacy row:
    the signature is reported as ``None`` and the document is counted with
    the same rules that apply to unversioned rows. That is the honest
    answer - the vectors cannot be attributed to a vector space.
    """
    missing, _ = _schema_state(db)
    column_missing = "documents.embedding_model" in missing

    columns = [Document.status, Document.chunk_count]
    if not column_missing:
        columns.append(Document.embedding_model)
    q = db.query(*columns)
    if owner_id is not None:
        q = q.filter(Document.owner_id == owner_id)
    rows = q.all()

    counts = {
        "current": 0,
        "stale": 0,
        "missing": 0,
        "pending": 0,
        "processing": 0,
        "failed": 0,
        "other": 0,
    }
    stored: dict[str, int] = {}
    for row in rows:
        status = row[0]
        chunk_count = int(row[1] or 0)
        signature = None if column_missing else row[2]
        if status == "indexed":
            if chunk_count <= 0:
                counts["missing"] += 1
            elif signature_is_current(signature):
                counts["current"] += 1
            else:
                counts["stale"] += 1
        elif status == "uploaded":
            counts["pending"] += 1
        elif status == "processing":
            counts["processing"] += 1
        elif status == "failed":
            counts["failed"] += 1
        else:
            counts["other"] += 1
        label = safe_signature_label(signature)
        stored[label] = stored.get(label, 0) + 1

    total = sum(counts.values())
    return {
        "documents_total": total,
        "documents_current": counts["current"],
        "documents_stale": counts["stale"],
        "documents_missing": counts["missing"],
        "documents_pending": counts["pending"],
        "documents_processing": counts["processing"],
        "documents_failed": counts["failed"],
        "documents_other": counts["other"],
        # A stale document is indexed in a different vector space: it cannot
        # be searched with the active provider until it is re-indexed. A
        # missing one has no vectors at all and needs a reprocess.
        "documents_needing_reindex": counts["stale"],
        "stored_signatures": dict(sorted(stored.items())),
    }


def stale_documents(db: DBSession, owner_id: str) -> list[dict]:
    """The owner's documents that are indexed in an incompatible vector space."""
    missing, _ = _schema_state(db)
    column_missing = "documents.embedding_model" in missing

    # Explicit columns instead of the ORM entity: loading a Document selects
    # every mapped column, which fails when the migration is not applied.
    columns = [
        Document.id,
        Document.owner_id,
        Document.original_filename,
        Document.status,
        Document.chunk_count,
    ]
    if not column_missing:
        columns.append(Document.embedding_model)
    rows = (
        db.query(*columns)
        .filter(Document.owner_id == owner_id, Document.status == "indexed")
        .order_by(Document.created_at)
        .all()
    )
    out = []
    for row in rows:
        signature = None if column_missing else row[5]
        if signature_is_current(signature):
            continue
        out.append(
            {
                "id": row[0],
                "name": row[2],
                "status": row[3],
                "chunk_count": int(row[4] or 0),
                "stored_label": safe_signature_label(signature),
                "stored_fingerprint": signature_fingerprint(signature),
            }
        )
    return out


def embedding_readiness(db: DBSession, owner_id: str | None = None) -> dict:
    """Combined view: identity + index compatibility + re-index work waiting.

    ``ready`` means: the schema carries the embedding identity, the provider
    is configured and its weights are available locally, and no indexed
    document is left in an incompatible vector space. A pending or failed
    document does not make the service unready - it is reported separately so
    the operator can see it.
    """
    identity = embedding_identity_status()
    missing, schema_ready = _schema_state(db)
    corpus = corpus_index_status(db, owner_id)
    reindex_pending = corpus["documents_needing_reindex"] > 0
    missing_documents = corpus["documents_missing"] > 0
    ready = (
        bool(schema_ready)
        and bool(identity["model_available"])
        and not reindex_pending
        and not missing_documents
    )
    reasons = []
    if not schema_ready:
        reasons.append(migration_required_message(missing))
    if not identity["model_available"]:
        reasons.append(f"embedding model not usable: {identity['model_detail']}")
    if reindex_pending:
        reasons.append(
            f"{corpus['documents_needing_reindex']} document(s) are indexed in a different "
            "vector space and must be re-indexed"
        )
    if missing_documents:
        reasons.append(
            f"{corpus['documents_missing']} document(s) have no stored vectors and must be "
            "reprocessed"
        )
    return {
        "ready": ready,
        "reasons": reasons,
        "identity": identity,
        "corpus": corpus,
        "schema": {"ready": schema_ready, "missing": missing},
    }


__all__ = [
    "STATE_CURRENT",
    "STATE_FAILED",
    "STATE_PENDING",
    "STATE_PROCESSING",
    "STATE_STALE",
    "corpus_index_status",
    "embedding_identity_status",
    "embedding_readiness",
    "stale_documents",
]
