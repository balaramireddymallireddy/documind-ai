"""Background ingestion pipeline.

Runs in a worker thread pool (no Redis by design at this scale). Steps:
validate -> store file -> parse -> chunk -> embed -> store chunks -> mark indexed.
Idempotent: reprocessing deletes prior chunks before re-embedding.

One document has at most one active ingestion job. The job row is created as
``queued`` before the work is submitted and is claimed as ``running`` by the
worker, so an API client sees queued/running/succeeded/failed instead of a
single opaque "processing". Duplicate submissions (a double-clicked reprocess,
a re-index request while an upload is still being embedded) are rejected here:
two concurrent swaps of the same document would otherwise race on the unique
``(document_id, chunk_index)`` constraint and could interleave commits.

Job bookkeeping and the private docstore live in :mod:`app.ingestion.jobs`;
their names are re-exported here because callers (and older tests) import them
from this module.
"""
import logging
import uuid

from sqlalchemy.orm import Session as DBSession

from app.db.session import get_session_factory
from app.ingestion import parsers
from app.ingestion.jobs import (
    _claim_job,
    _finish_job,
    _now,
    active_job,  # noqa: F401 - re-exported for API callers
    enqueue,  # noqa: F401 - re-exported for API callers
    latest_job,  # noqa: F401 - re-exported for API callers
    latest_jobs,  # noqa: F401 - re-exported for API callers
    read_file,
    store_file,  # noqa: F401 - re-exported for API callers
)
from app.models.models import Document, DocumentChunk
from app.rag import vector_store
from app.rag.providers import ProviderError, embed_texts, embedding_signature

logger = logging.getLogger("documind.ingestion")

#: Names this module re-exports from :mod:`app.ingestion.jobs` so existing
#: call sites and tests keep importing them from here.
__all__ = [
    "active_job",
    "enqueue",
    "latest_job",
    "latest_jobs",
    "mark_document",
    "process_document",
    "process_document_blocking",
    "read_file",
    "store_file",
]


def _chunk_pages(pages: list[dict]) -> list[dict]:
    from app.rag.chunking import chunk_pages
    return chunk_pages(pages)


def mark_document(db: DBSession, doc: Document, status: str, error: str = "") -> None:
    doc.status = status
    doc.error_message = error[:500]
    db.commit()


def _failure_status(previous_status: str, had_index: bool) -> str:
    """Status to record when an ingestion attempt fails.

    A failed *re-index* must not destroy the last usable state: the previous
    chunks are still in the database (the swap was rolled back), so the
    document goes back to "indexed" and keeps serving answers from its old
    vectors. A failed first-time upload has nothing to fall back to and is
    marked "failed".
    """
    if had_index and previous_status == "indexed":
        return "indexed"
    return "failed"


def process_document(document_id: str, attempt: int = 1, job_id: str | None = None) -> None:
    """Full ingestion for one document; opens its own DB session.

    Re-indexing an already indexed document is safe: the previous chunks stay
    untouched until the new ones are ready, and a failure restores the previous
    status so the last usable index keeps serving answers.

    ``job_id`` is the queued job created by :func:`app.ingestion.jobs.enqueue`;
    when omitted (direct callers, the evaluation seeder) a running job is
    created here.
    """
    factory = get_session_factory()
    db = factory()
    job_pk = ""
    started = _now()
    previous_status = ""
    had_index = False
    try:
        doc = db.query(Document).filter(Document.id == document_id).one_or_none()
        if not doc:
            logger.warning("Ingestion for missing document %s skipped", document_id)
            return
        previous_status = doc.status
        had_index = bool(doc.chunk_count) and doc.status == "indexed"
        job_pk = _claim_job(db, doc.id, attempt, job_id).id
        try:
            db.commit()
        except Exception:
            db.rollback()
        mark_document(db, doc, "processing")

        data = read_file(doc.owner_id, doc.stored_filename)
        ftype = parsers.detect_type(doc.original_filename, doc.content_type, data)
        parser = parsers.PARSERS.get(ftype)
        if not parser:
            raise parsers.IngestionError(f"Unsupported file type for this pipeline ({ftype or 'unknown'}).")
        pages = parser(data)
        page_count = max([p["page_number"] or 1 for p in pages], default=None)
        chunks = _chunk_pages(pages)
        if not chunks:
            raise parsers.IngestionError("The document contains no readable text to index.")
        # Resolve identity from the same settings that produced the vectors, so
        # the stored signature always describes the stored vector space.
        signature = embedding_signature()
        try:
            vectors = embed_texts([c["text"] for c in chunks])
        except ProviderError as e:
            raise parsers.IngestionError(str(e))
        # idempotent: clear previous chunks before inserting fresh ones
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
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
        db.bulk_insert_mappings(DocumentChunk, rows)
        # PostgreSQL + pgvector: mirror the same vectors into the ANN column.
        # No-op on SQLite or when the extension/column is unavailable.
        vector_store.write_embeddings(db, [(r["id"], r["embedding_json"]) for r in rows])
        doc.chunk_count = len(chunks)
        doc.page_count = page_count
        doc.embedding_model = signature
        mark_document(db, doc, "indexed")
        _finish_job(db, job_pk, "done", "", started)
    except (parsers.IngestionError, ProviderError) as e:
        db.rollback()
        doc = db.query(Document).filter(Document.id == document_id).one_or_none()
        if doc:
            # safe, client-visible failure message; log full detail separately
            detail = str(e)
            mark_document(db, doc, _failure_status(previous_status, had_index), detail)
        _finish_job(db, job_pk, "failed", str(e), started)
        logger.info("Ingestion failed for %s: %s", document_id, type(e).__name__)
    except Exception as e:
        db.rollback()
        doc = db.query(Document).filter(Document.id == document_id).one_or_none()
        if doc:
            mark_document(
                db, doc, _failure_status(previous_status, had_index), "Internal processing error."
            )
        _finish_job(db, job_pk, "failed", f"internal: {type(e).__name__}", started)
        logger.exception("Ingestion crashed for %s", document_id)
    finally:
        db.close()


def process_document_blocking(document_id: str, attempt: int = 1) -> None:
    """Run ingestion synchronously (used by the evaluation CLI/seed path)."""
    process_document(document_id, attempt)
