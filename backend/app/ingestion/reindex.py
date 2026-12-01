"""Explicit, reversible migration of a corpus into a new embedding vector space.

Switching the embedding provider (for example ``mock`` -> ``sentence_transformers``)
changes the vector space. Stored vectors from the old space are meaningless in the
new one, so every document must be re-embedded. This module performs that
migration with the guarantees an operator needs:

* **Never mixes vector spaces.** A document is re-indexed by replacing *all* of
  its chunks in a single transaction, so a document never holds vectors from two
  spaces at once, and retrieval only ever compares vectors whose stored
  signature is accepted for the active provider.
* **Never loses the last usable state.** Everything that can fail (reading the
  file, parsing, chunking, embedding) happens *before* the database is touched.
  The swap itself is one transaction: if it fails, the rollback restores the
  previous chunks, the previous signature and the previous status.
* **Never silently downgrades.** A provider that cannot produce vectors raises
  ``ProviderError``; the document keeps its old index and the error is reported.
* **Never re-indexes by itself.** Nothing here runs at import time or on
  application startup. The operator drives it, dry-run first (see
  ``scripts/reindex_embeddings.py``).

Identity rules live in :mod:`app.rag.providers`: a stored signature is
"current" when it is in ``accepted_embedding_signatures()`` (plus the legacy
``NULL`` rows while the mock provider is active, because those vectors were
produced by the mock hash embedder).
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.ingestion import parsers
from app.models.models import Document, DocumentChunk, IngestionJob
from app.rag import vector_store
from app.rag.providers import (
    ENDPOINT_IDENTITY_PROVIDERS,
    ProviderError,
    accepted_embedding_signatures,
    describe_embedding_signature,
    embed_texts,
    embedding_identity,
    embedding_signature,
    endpoint_fingerprint,
    legacy_null_identity_compatible,
    parse_embedding_signature,
    safe_embedding_label,
    safe_signature_label,
    signature_fingerprint,
)

logger = logging.getLogger("documind.reindex")

#: Index states an operator can distinguish.
STATE_CURRENT = "current"        # indexed with the active embedding model
STATE_STALE = "stale"            # indexed, but with a different embedding model
STATE_PENDING = "pending"        # uploaded, not indexed yet
STATE_QUEUED = "queued"          # a job is queued, not started yet
STATE_PROCESSING = "processing"  # first-time ingestion is running
STATE_REINDEXING = "reindexing"  # re-embedding, previous index still in place
STATE_MISSING = "missing"        # marked indexed, but no vectors are stored
STATE_FAILED = "failed"          # last ingestion attempt failed

#: What has to happen to a document.
ACTION_NONE = "none"
ACTION_WAIT = "wait"             # work is already queued or running
ACTION_REINDEX = "reindex"       # re-embed the existing index
ACTION_REPROCESS = "reprocess"   # re-ingest the original file from scratch


def accepted_signatures() -> set[str | None]:
    """Stored signatures that may be compared with the active query vector."""
    accepted: set[str | None] = set(accepted_embedding_signatures())
    if legacy_null_identity_compatible():
        # Unversioned rows predate signatures and were produced by the mock
        # hash embedder, so they belong to the mock vector space.
        accepted.add(None)
    return accepted


def signature_is_current(stored: str | None) -> bool:
    """Whether vectors with this stored signature belong to the active space."""
    return stored in accepted_signatures()


def index_state(doc: Document, *, reindexing: bool = False) -> str:
    """Derive the operator-visible index state of a document.

    ``reindexing`` distinguishes a rebuild (chunks exist, the old index is
    still in place until the swap) from a first-time ingestion, using the
    chunk count so a list request needs no extra query per document.
    """
    chunks = int(doc.chunk_count or 0)
    if doc.status == "failed":
        return STATE_FAILED
    if doc.status == "uploaded":
        return STATE_PENDING
    if doc.status == "processing":
        return STATE_REINDEXING if chunks else STATE_PROCESSING
    if reindexing:
        return STATE_REINDEXING
    if chunks <= 0:
        # An "indexed" document without vectors cannot be retrieved; it must
        # be ingested again rather than trusted as current.
        return STATE_MISSING
    if not signature_is_current(doc.embedding_model):
        return STATE_STALE
    return STATE_CURRENT


def needs_reindex(doc: Document) -> bool:
    """Whether this document's vectors are in a different vector space."""
    if doc.status in ("uploaded", "processing"):
        # Not indexed yet: it will be embedded with the active provider anyway.
        return False
    if doc.status == "failed":
        # Nothing usable is stored; this document needs a full reprocess.
        return False
    if int(doc.chunk_count or 0) <= 0:
        # No vectors to replace: this is a reprocess, not a re-embed.
        return False
    return not signature_is_current(doc.embedding_model)


def needs_reprocess(doc: Document) -> bool:
    """Whether the document must be ingested again from its original file."""
    return doc.status == "failed" or (
        doc.status not in ("uploaded", "processing") and int(doc.chunk_count or 0) <= 0
    )


# ------------------------------------------------------- per-document health


def _stored_identity(stored: str | None) -> dict:
    """Safe description of the vector space a document was indexed in."""
    parsed = parse_embedding_signature(stored)
    if parsed is None:
        return {
            "provider": None,
            "model": None,
            "dimensions": None,
            "label": safe_signature_label(stored),
            "fingerprint": signature_fingerprint(stored),
            "endpoint_fingerprint": "",
        }
    return {
        "provider": parsed["provider"],
        "model": parsed["model"],
        "dimensions": parsed["dimensions"],
        "label": safe_signature_label(stored),
        "fingerprint": signature_fingerprint(stored),
        "endpoint_fingerprint": endpoint_fingerprint(parsed["endpoint"]),
    }


def active_identity() -> dict:
    """Safe description of the vector space the application writes today."""
    identity = embedding_identity()
    return {
        "provider": identity.provider,
        "model": identity.model,
        "dimensions": identity.dimensions,
        "label": safe_embedding_label(identity.provider, identity.model, identity.dimensions),
        "fingerprint": signature_fingerprint(identity.signature),
        "endpoint_fingerprint": endpoint_fingerprint(identity.endpoint),
    }


def _job_summary(job: IngestionJob | None) -> dict | None:
    if job is None:
        return None
    return {
        "id": job.id,
        "status": job.status,
        "attempt": int(job.attempt or 1),
        "error": (job.error_message or "")[:400],
        "duration_ms": int(job.duration_ms or 0),
        "created_at": job.created_at.isoformat() if job.created_at else None,
    }


def embedding_health(doc: Document, *, job: IngestionJob | None = None) -> dict:
    """Document-level embedding health, safe to return to its owner.

    Answers four questions without disclosing credentials or endpoint URLs:
    which space the document is indexed in, whether that space is the active
    one, whether the document can be retrieved right now, and what the owner
    should do about it. ``job`` is the queued/running (or last) ingestion job
    when the caller already loaded it; without it the state is derived from
    the document row alone, so a list request stays one query.
    """
    chunks = int(doc.chunk_count or 0)
    stored = doc.embedding_model
    compatible = signature_is_current(stored)
    active = active_identity()
    stored_identity = _stored_identity(stored)
    job_status = (job.status if job is not None else "") or ""

    # The document row is authoritative for what is running. A job row can
    # still say "running" in the instant between the final "indexed" commit
    # and the job's own "done" commit; deriving the state from the job there
    # would report a finished document as "reindexing".
    if doc.status == "failed":
        state = STATE_FAILED
        reason = (doc.error_message or "The last ingestion attempt failed.")[:400]
        action = ACTION_REPROCESS
    elif doc.status == "uploaded":
        state = STATE_PENDING
        reason = "Waiting to be indexed for the first time."
        action = ACTION_WAIT
    elif doc.status == "processing":
        state = STATE_REINDEXING if chunks else STATE_PROCESSING
        reason = (
            "A re-index is running; the previous index stays in place until the "
            "new one is written."
            if chunks
            else "The document is being indexed for the first time."
        )
        action = ACTION_WAIT
    elif job_status == "queued":
        state = STATE_QUEUED
        reason = "A re-index is queued and will start shortly."
        action = ACTION_WAIT
    elif chunks <= 0:
        state = STATE_MISSING
        reason = "No vectors are stored for this document, so it cannot be searched."
        action = ACTION_REPROCESS
    elif not compatible:
        state = STATE_STALE
        reason = _stale_reason(stored, stored_identity, active)
        action = ACTION_REINDEX if chunks else ACTION_REPROCESS
    else:
        state = STATE_CURRENT
        reason = "Indexed in the active vector space and ready for retrieval."
        action = ACTION_NONE

    return {
        "state": state,
        "compatible": compatible,
        "ready_for_retrieval": doc.status == "indexed" and compatible and chunks > 0,
        "reason": reason,
        "recommended_action": action,
        "active": active,
        "stored": stored_identity if (stored is not None or chunks > 0) else None,
        "job": _job_summary(job),
    }


def _stale_reason(stored: str | None, stored_identity: dict, active: dict) -> str:
    """Explain *why* the stored vectors cannot be searched, without the URL."""
    if stored is None:
        return (
            "This document was indexed before embedding identities existed. Its vectors "
            f"can only be verified under the mock embedder; the active space is {active['label']}."
        )
    parsed = parse_embedding_signature(stored)
    if (
        parsed is not None
        and parsed["version"] == 1
        and parsed["provider"] in ENDPOINT_IDENTITY_PROVIDERS
    ):
        return (
            f"Indexed with {stored_identity['label']}, which does not record the provider "
            "endpoint, so its vectors cannot be proven to come from the configured service. "
            "Re-index the document to verify and rebuild it."
        )
    return (
        f"Indexed with {stored_identity['label']}, but the active embedder is "
        f"{active['label']}. Vectors from different spaces are never compared, so the "
        "document is not searchable until it is re-indexed."
    )


@dataclass
class ReindexCandidate:
    """One document considered for re-indexing."""

    document_id: str
    owner_id: str
    filename: str
    status: str
    state: str
    stored_signature: str | None
    stored_signature_label: str
    chunk_count: int
    action: str = ACTION_NONE
    needs_reindex: bool = False
    blocked: str = ""

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "status": self.status,
            "state": self.state,
            "stored_signature": self.stored_signature,
            "stored_signature_label": self.stored_signature_label,
            "chunk_count": self.chunk_count,
            "action": self.action,
            "needs_reindex": self.needs_reindex,
            "blocked": self.blocked,
        }


@dataclass
class ReindexPlan:
    """What a re-index would do, without doing it."""

    signature: str
    provider: str
    model: str
    dimensions: int
    accepted_signatures: list[str]
    total_documents: int = 0
    current_documents: int = 0
    stale_documents: int = 0
    pending_documents: int = 0
    missing_documents: int = 0
    failed_documents: int = 0
    candidates: list[ReindexCandidate] = field(default_factory=list)

    @property
    def affected(self) -> int:
        """Documents that would be re-embedded (and can be)."""
        return sum(
            1 for c in self.candidates if c.needs_reindex and c.action == ACTION_REINDEX and not c.blocked
        )

    @property
    def blocked(self) -> int:
        return sum(1 for c in self.candidates if c.needs_reindex and c.blocked)

    @property
    def reprocess(self) -> int:
        """Documents that need a full re-ingest (not a re-embed)."""
        return sum(1 for c in self.candidates if c.action == ACTION_REPROCESS)

    def to_dict(self) -> dict:
        return {
            "signature": self.signature,
            "provider": self.provider,
            "model": self.model,
            "dimensions": self.dimensions,
            "accepted_signatures": self.accepted_signatures,
            "total_documents": self.total_documents,
            "current_documents": self.current_documents,
            "stale_documents": self.stale_documents,
            "pending_documents": self.pending_documents,
            "missing_documents": self.missing_documents,
            "failed_documents": self.failed_documents,
            "affected": self.affected,
            "blocked": self.blocked,
            "reprocess": self.reprocess,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def _stored_file_path(doc: Document) -> Path:
    s = get_settings()
    return Path(s.storage_dir) / "docstore" / doc.owner_id / doc.stored_filename


def plan_reindex(
    db: DBSession,
    *,
    owner_id: str | None = None,
    document_ids: list[str] | None = None,
    include_current: bool = False,
) -> ReindexPlan:
    """Report which documents would be re-embedded. Read-only: never mutates."""
    s = get_settings()
    query = db.query(Document)
    if owner_id:
        query = query.filter(Document.owner_id == owner_id)
    if document_ids:
        query = query.filter(Document.id.in_(document_ids))
    docs = query.order_by(Document.created_at).all()

    plan = ReindexPlan(
        signature=embedding_signature(),
        provider=s.embedding_provider,
        model=s.embedding_model,
        dimensions=int(s.embedding_dimensions),
        accepted_signatures=sorted(str(x) for x in accepted_signatures() if x is not None),
    )
    for doc in docs:
        plan.total_documents += 1
        state = index_state(doc)
        candidate = ReindexCandidate(
            document_id=doc.id,
            owner_id=doc.owner_id,
            filename=doc.original_filename,
            status=doc.status,
            state=state,
            stored_signature=doc.embedding_model,
            stored_signature_label=describe_embedding_signature(doc.embedding_model),
            chunk_count=int(doc.chunk_count or 0),
        )
        if state == STATE_CURRENT:
            plan.current_documents += 1
        elif state == STATE_STALE:
            plan.stale_documents += 1
        elif state == STATE_PENDING:
            plan.pending_documents += 1
        elif state == STATE_MISSING:
            plan.missing_documents += 1
        elif state == STATE_FAILED:
            plan.failed_documents += 1

        if state == STATE_STALE:
            candidate.needs_reindex = True
            candidate.action = ACTION_REINDEX
            if not doc.stored_filename or not _stored_file_path(doc).is_file():
                candidate.blocked = "stored file is missing"
            elif candidate.chunk_count <= 0:
                candidate.blocked = "no indexed chunks"
        elif state in (STATE_FAILED, STATE_MISSING):
            # Nothing usable is stored (a failure or an empty index): this
            # needs a full ingest, which the plan reports rather than hides.
            candidate.action = ACTION_REPROCESS
            if not doc.stored_filename or not _stored_file_path(doc).is_file():
                candidate.blocked = "stored file is missing"
        elif not include_current:
            continue
        plan.candidates.append(candidate)
    return plan


def _read_and_chunk(doc: Document) -> tuple[list[dict], int | None]:
    """Parse the stored file and chunk it. Raises on unreadable input."""
    from app.ingestion.pipeline import read_file
    from app.rag.chunking import chunk_pages

    data = read_file(doc.owner_id, doc.stored_filename)
    ftype = parsers.detect_type(doc.original_filename, doc.content_type, data)
    parser = parsers.PARSERS.get(ftype)
    if not parser:
        raise parsers.IngestionError(
            f"Unsupported file type for this pipeline ({ftype or 'unknown'})."
        )
    pages = parser(data)
    page_count = max([p["page_number"] or 1 for p in pages], default=None)
    chunks = chunk_pages(pages)
    if not chunks:
        raise parsers.IngestionError("The document contains no readable text to index.")
    return chunks, page_count


def reindex_document(db: DBSession, document_id: str, *, attempt: int = 1) -> dict:
    """Re-embed one document into the active vector space.

    The document id, owner, file, metadata, conversations and permissions are
    never touched: only the chunk rows and the document's index bookkeeping are
    replaced. On any failure the previous chunks, signature and status are
    preserved (the swap runs inside one transaction).
    """
    started = time.monotonic()
    doc = db.query(Document).filter(Document.id == document_id).one_or_none()
    if doc is None:
        return _outcome(document_id, "error", error="document not found")
    if not doc.stored_filename:
        return _outcome(document_id, "error", error="document has no stored file")

    previous_signature = doc.embedding_model
    previous_status = doc.status

    # 1. Everything that can fail happens before the database is touched.
    try:
        chunks, page_count = _read_and_chunk(doc)
        vectors = embed_texts([c["text"] for c in chunks])
    except (parsers.IngestionError, ProviderError) as exc:
        message = str(exc)
        logger.info("Re-index of %s aborted before writing: %s", document_id, type(exc).__name__)
        return _outcome(
            document_id,
            "error",
            error=message,
            previous_signature=previous_signature,
            previous_status=previous_status,
            duration_ms=_elapsed(started),
        )
    except Exception as exc:  # noqa: BLE001 - unexpected parse/embed failure
        return _outcome(
            document_id,
            "error",
            error=f"unexpected failure: {type(exc).__name__}",
            previous_signature=previous_signature,
            previous_status=previous_status,
            duration_ms=_elapsed(started),
        )

    # 2. The swap: delete the old chunks and insert the new ones atomically.
    signature = embedding_signature()
    job = IngestionJob(document_id=doc.id, attempt=attempt, status="running")
    db.add(job)
    db.commit()
    job_id = job.id
    rows = [
        {
            "id": uuid.uuid4().hex,
            "document_id": doc.id,
            "owner_id": doc.owner_id,
            "chunk_index": c["chunk_index"],
            "text": c["text"],
            "page_number": c["page_number"],
            "section": c["section"],
            "embedding_json": vectors[i],
            "embedding_model": signature,
            "token_estimate": c["token_estimate"],
        }
        for i, c in enumerate(chunks)
    ]
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
        db.bulk_insert_mappings(DocumentChunk, rows)
        mirrored = vector_store.write_embeddings(
            db, [(r["id"], r["embedding_json"]) for r in rows]
        )
        doc.chunk_count = len(rows)
        doc.page_count = page_count
        doc.embedding_model = signature
        doc.status = "indexed"
        doc.error_message = ""
        job.status = "done"
        job.duration_ms = _elapsed(started)
        db.commit()
        # The bulk delete bypassed the identity map: drop the stale chunk
        # collection so later reads see the new rows.
        db.expire(doc)
    except Exception as exc:  # noqa: BLE001 - rollback restores the old index
        db.rollback()
        logger.exception("Re-index of %s failed; previous index preserved", document_id)
        failed_job = db.query(IngestionJob).filter(IngestionJob.id == job_id).one_or_none()
        if failed_job is not None:
            failed_job.status = "failed"
            failed_job.error_message = f"reindex: {type(exc).__name__}"[:400]
            failed_job.duration_ms = _elapsed(started)
            db.commit()
        return _outcome(
            document_id,
            "error",
            error=f"index swap failed: {type(exc).__name__}",
            previous_signature=previous_signature,
            previous_status=previous_status,
            duration_ms=_elapsed(started),
        )

    return _outcome(
        document_id,
        "reindexed",
        chunks=len(rows),
        signature=signature,
        previous_signature=previous_signature,
        previous_status=previous_status,
        duration_ms=_elapsed(started),
        pgvector_mirrored=mirrored,
    )


def reindex_documents(
    db: DBSession,
    document_ids: list[str],
    *,
    batch_size: int = 5,
    attempt: int = 1,
    progress=None,
) -> dict:
    """Re-index documents in bounded batches; a failure never stops the batch.

    Returns a summary with one entry per document. Every document is attempted
    independently, so a broken file cannot block the rest of the corpus and a
    retry simply re-processes the documents that failed.
    """
    batch_size = max(1, int(batch_size))
    results: list[dict] = []
    ids = list(document_ids)
    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        for document_id in batch:
            outcome = reindex_document(db, document_id, attempt=attempt)
            results.append(outcome)
            if progress is not None:
                progress(outcome)
    succeeded = sum(1 for r in results if r["status"] == "reindexed")
    return {
        "processed": len(results),
        "succeeded": succeeded,
        "failed": len(results) - succeeded,
        "batch_size": batch_size,
        "results": results,
    }


def _elapsed(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _outcome(
    document_id: str,
    status: str,
    *,
    error: str = "",
    chunks: int = 0,
    signature: str | None = None,
    previous_signature: str | None = None,
    previous_status: str | None = None,
    duration_ms: int = 0,
    pgvector_mirrored: int = 0,
) -> dict:
    return {
        "document_id": document_id,
        "status": status,
        "error": error,
        "chunks": chunks,
        "signature": signature,
        "previous_signature": previous_signature,
        "previous_status": previous_status,
        "duration_ms": duration_ms,
        "pgvector_mirrored": pgvector_mirrored,
    }
