"""Background ingestion pipeline.

Runs in a worker thread pool (no Redis by design at this scale). Steps:
validate -> store file -> parse -> chunk -> embed -> store chunks -> mark indexed.
Idempotent: reprocessing deletes prior chunks before re-embedding.
"""
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.ingestion import parsers
from app.models.models import Document, DocumentChunk, IngestionJob
from app.rag.providers import ProviderError, embed_texts

logger = logging.getLogger("documind.ingestion")
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ingest")


def store_file(data: bytes, original_filename: str, owner_id: str) -> tuple[str, str]:
    """Store the upload privately; return (stored_filename, relative_path)."""
    s = get_settings()
    docstore = Path(s.storage_dir) / "docstore" / owner_id
    docstore.mkdir(parents=True, exist_ok=True)
    ext = parsers.detect_type(original_filename, "", data)
    ext = ext if ext in parsers.PARSERS else "bin"
    stored = f"{uuid.uuid4().hex}.{ext}"
    path = docstore / stored
    path.write_bytes(data)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return stored, str(path)


def read_file(owner_id: str, stored_filename: str) -> bytes:
    s = get_settings()
    path = Path(s.storage_dir) / "docstore" / owner_id / stored_filename
    if not path.is_file():
        raise parsers.IngestionError("Stored document file is missing.")
    return path.read_bytes()


def mark_document(db: DBSession, doc: Document, status: str, error: str = "") -> None:
    doc.status = status
    doc.error_message = error[:500]
    db.commit()


def process_document(document_id: str, attempt: int = 1) -> None:
    """Full ingestion for one document; opens its own DB session."""
    factory = get_session_factory()
    db = factory()
    job: IngestionJob | None = None
    started = _now()
    try:
        doc = db.query(Document).filter(Document.id == document_id).one_or_none()
        if not doc:
            logger.warning("Ingestion for missing document %s skipped", document_id)
            return
        job = IngestionJob(document_id=doc.id, attempt=attempt, status="running")
        db.add(job)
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
        try:
            vectors = embed_texts([c["text"] for c in chunks])
        except ProviderError as e:
            raise parsers.IngestionError(str(e))
        # idempotent: clear previous chunks before inserting fresh ones
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
        db.bulk_insert_mappings(
            DocumentChunk,
            [
                {
                    "document_id": doc.id,
                    "owner_id": doc.owner_id,
                    "chunk_index": c["chunk_index"],
                    "text": c["text"],
                    "page_number": c["page_number"],
                    "section": c["section"],
                    "embedding_json": vectors[i],
                    "token_estimate": c["token_estimate"],
                }
                for i, c in enumerate(chunks)
            ],
        )
        doc.chunk_count = len(chunks)
        doc.page_count = page_count
        mark_document(db, doc, "indexed")
        if job:
            job.status, job.error_message = "done", ""
            job.duration_ms = _now() - started
            db.commit()
    except (parsers.IngestionError, ProviderError) as e:
        db.rollback()
        doc = db.query(Document).filter(Document.id == document_id).one_or_none()
        if doc:
            # safe, client-visible failure message; log full detail separately
            detail = str(e)
            mark_document(db, doc, "failed", detail)
        if job:
            job.status, job.error_message = "failed", str(e)[:400]
            job.duration_ms = _now() - started
            db.commit()
        logger.info("Ingestion failed for %s: %s", document_id, type(e).__name__)
    except Exception as e:
        db.rollback()
        doc = db.query(Document).filter(Document.id == document_id).one_or_none()
        if doc:
            mark_document(db, doc, "failed", "Internal processing error.")
        if job:
            job.status, job.error_message = "failed", f"internal: {type(e).__name__}"
            db.commit()
        logger.exception("Ingestion crashed for %s", document_id)
    finally:
        db.close()


def _chunk_pages(pages: list[dict]) -> list[dict]:
    from app.rag.chunking import chunk_pages
    return chunk_pages(pages)


def _now() -> int:
    import time
    return int(time.monotonic() * 1000)


def enqueue(document_id: str, attempt: int = 1) -> None:
    """Queue ingestion work; never blocks the request thread."""
    _executor.submit(process_document, document_id, attempt)


def process_document_blocking(document_id: str, attempt: int = 1) -> None:
    """Run ingestion synchronously (used by the evaluation CLI/seed path)."""
    process_document(document_id, attempt)
