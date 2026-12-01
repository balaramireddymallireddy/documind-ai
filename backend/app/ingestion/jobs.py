"""Ingestion job bookkeeping and private document storage.

Extracted from :mod:`app.ingestion.pipeline` so the job lifecycle can be
reviewed, tested and changed independently of what the pipeline does with the
parsed text. This module owns:

* the single-worker-pool executor and the enqueue lock;
* the ``queued -> running -> done/failed`` transition of ``ingestion_jobs``;
* abandonment detection for a job whose worker died;
* writing an upload to, and reading it back from, the private docstore.

It deliberately knows nothing about chunking, embeddings or vector spaces: the
worker callable is resolved from :mod:`app.ingestion.pipeline` at submission
time, which keeps the dependency one-directional (pipeline imports this module,
never the reverse at import time).
"""
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.ingestion import parsers
from app.models.models import IngestionJob

logger = logging.getLogger("documind.ingestion")
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ingest")

#: Serialises "is a job already active?" + "create the queued job" so two
#: requests cannot both enqueue the same document (single-process deployment).
_ENQUEUE_LOCK = threading.Lock()

#: A queued/running job older than this is considered abandoned (worker crash)
#: and no longer blocks a new attempt. Deliberately generous: a large document
#: on a CPU embedder can legitimately take many minutes.
STALE_JOB_SECONDS = 3600


def _now() -> int:
    return int(time.monotonic() * 1000)


def _job_age_seconds(created_at: datetime | None) -> float:
    if created_at is None:
        return 0.0
    now = datetime.now(created_at.tzinfo) if created_at.tzinfo else datetime.now(timezone.utc).replace(tzinfo=None)
    return max((now - created_at).total_seconds(), 0.0)


def active_job(db: DBSession, document_id: str) -> IngestionJob | None:
    """The queued/running job of a document, if it is still alive.

    An abandoned job (worker crashed, process restarted) is failed here so the
    document does not stay un-ingestable for ever.
    """
    job = (
        db.query(IngestionJob)
        .filter(
            IngestionJob.document_id == document_id,
            IngestionJob.status.in_(("queued", "running")),
        )
        .order_by(IngestionJob.created_at.desc())
        .first()
    )
    if job is None:
        return None
    if _job_age_seconds(job.created_at) > STALE_JOB_SECONDS:
        logger.warning("Ingestion job %s for %s was abandoned; releasing it", job.id, document_id)
        job.status = "failed"
        job.error_message = "abandoned: the worker did not finish this job"
        db.commit()
        return None
    return job


def latest_job(db: DBSession, document_id: str) -> IngestionJob | None:
    """The most recent ingestion attempt of a document (any status).

    Used for the document's reported status: a failed job must stay visible
    after it ended, otherwise the owner only sees "stale" with no explanation.
    """
    return (
        db.query(IngestionJob)
        .filter(IngestionJob.document_id == document_id)
        .order_by(IngestionJob.created_at.desc())
        .first()
    )


def latest_jobs(db: DBSession, document_ids: list[str]) -> dict[str, IngestionJob]:
    """The most recent job per document, in one query (for list responses)."""
    if not document_ids:
        return {}
    rows = (
        db.query(IngestionJob)
        .filter(IngestionJob.document_id.in_(document_ids))
        .order_by(IngestionJob.created_at)
        .all()
    )
    # Ascending order: the newest row of each document wins.
    return {job.document_id: job for job in rows}


def _claim_job(
    db: DBSession, document_id: str, attempt: int, job_id: str | None
) -> IngestionJob:
    """Mark this attempt running, reusing the queued row created by ``enqueue``."""
    job = db.get(IngestionJob, job_id) if job_id else active_job(db, document_id)
    if job is None:
        job = IngestionJob(document_id=document_id, attempt=attempt, status="running")
        db.add(job)
        # Flush so the surrogate id exists before the caller records it: a
        # direct caller (no queued job) needs ``job_pk`` to close the job out.
        db.flush()
        return job
    job.status = "running"
    job.attempt = attempt
    job.error_message = ""
    job.duration_ms = 0
    return job


def _finish_job(db: DBSession, job_pk: str, status: str, error: str, started: int) -> None:
    """Record the terminal state of a job, re-reading it after a rollback."""
    if not job_pk:
        return
    job = db.query(IngestionJob).filter(IngestionJob.id == job_pk).one_or_none()
    if job is None:
        return
    job.status = status
    job.error_message = (error or "")[:400]
    job.duration_ms = _now() - started
    try:
        db.commit()
    except Exception:  # noqa: BLE001 - bookkeeping must not mask the outcome
        db.rollback()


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


def enqueue(document_id: str, attempt: int = 1) -> str | None:
    """Queue ingestion work; never blocks the request thread.

    Returns the queued job id, or ``None`` when the document already has an
    active job (the caller rejects the request instead of racing a second
    chunk swap for the same document).
    """
    # Imported here so this module stays independent of the pipeline's
    # ingestion steps and no import cycle exists at module load time.
    from app.ingestion.pipeline import process_document

    with _ENQUEUE_LOCK:
        db = get_session_factory()()
        try:
            if active_job(db, document_id) is not None:
                return None
            job = IngestionJob(document_id=document_id, attempt=attempt, status="queued")
            db.add(job)
            db.commit()
            job_pk = job.id
        finally:
            db.close()
    _executor.submit(process_document, document_id, attempt, job_pk)
    return job_pk
