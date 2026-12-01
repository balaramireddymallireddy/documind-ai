from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session as DBSession

from app.api.deps import check_rate_limit, get_owned_collection, get_owned_document, require_auth
from app.core.config import get_settings
from app.db.session import get_db
from app.ingestion import parsers
from app.ingestion.pipeline import active_job, enqueue, latest_job, latest_jobs, store_file
from app.ingestion.reindex import embedding_health, index_state
from app.models.models import Document, IngestionJob, user_collection
from app.schemas.schemas import (
    CollectionIn,
    CollectionOut,
    DocumentListOut,
    DocumentOut,
    EmbeddingHealthOut,
    ReindexStartedOut,
)

router = APIRouter(tags=["documents"])


def _doc_out(db: DBSession, doc: Document, job: IngestionJob | None = None) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        original_filename=doc.original_filename,
        content_type=doc.content_type,
        file_ext=doc.file_ext,
        file_size=doc.file_size,
        sha256=doc.sha256,
        page_count=doc.page_count,
        status=doc.status,
        error_message=doc.error_message,
        chunk_count=doc.chunk_count,
        embedding=EmbeddingHealthOut(**embedding_health(doc, job=job)),
        index_state=index_state(doc),
        collection_ids=[c.id for c in doc.collections],
        created_at=doc.created_at.isoformat() if doc.created_at else None,
    )


def _index_state_condition(index_state: str, *, column_present: bool = True):
    """SQL filter for the operator-visible index state.

    ``column_present`` is ``False`` only when ``documents.embedding_model`` does
    not exist in the connected database (a schema that predates migration
    ``0004_embedding_identity``). Every row is then an unversioned legacy row,
    and its state follows exactly the same rule as the per-row label in
    ``reindex.index_state()``: an unversioned row belongs to the mock vector
    space (``legacy_ok``) and is otherwise unverifiable. The filter must agree
    with that label, so a filter that cannot match any row is expressed as
    ``false()`` instead of a no-op that would list documents under the wrong
    state.

    "stale" means: indexed, but with vectors from a different vector space, so
    the document cannot be searched with the active embedding provider.
    """
    from sqlalchemy import and_, false, or_

    from app.ingestion.reindex import accepted_signatures

    accepted = accepted_signatures()
    known = [s for s in accepted if s is not None]
    legacy_ok = None in accepted
    if not column_present:
        # No signature column: status and chunk_count still exist, so every
        # state except the two signature-dependent ones is exact. An indexed
        # row with chunks is "current" only when unversioned vectors are in the
        # active space (mock provider); otherwise they are "stale" because
        # their vector space cannot be verified.
        if index_state == "current":
            if not legacy_ok:
                return false()
            return and_(Document.status == "indexed", Document.chunk_count > 0)
        if index_state == "stale":
            if legacy_ok:
                # Unversioned rows are current here, so nothing is stale.
                return false()
            return and_(Document.status == "indexed", Document.chunk_count > 0)
        if index_state == "missing":
            return and_(Document.status == "indexed", Document.chunk_count <= 0)
        if index_state == "reindexing":
            return and_(Document.status == "processing", Document.chunk_count > 0)
        return None
    if index_state == "stale":
        clauses = []
        if known:
            clauses.append(Document.embedding_model.notin_(known))
        if legacy_ok:
            # Legacy unversioned rows are still in the active space.
            return and_(Document.status == "indexed", or_(*clauses)) if clauses else None
        clauses.append(Document.embedding_model.is_(None))
        return and_(Document.status == "indexed", or_(*clauses))
    if index_state == "current":
        clauses = [Document.embedding_model.in_(known)] if known else []
        if legacy_ok:
            clauses.append(Document.embedding_model.is_(None))
        if not clauses:
            return None
        # "current" also requires vectors: an indexed row without chunks is
        # reported as "missing", not as up to date.
        return and_(Document.status == "indexed", Document.chunk_count > 0, or_(*clauses))
    if index_state == "missing":
        return and_(Document.status == "indexed", Document.chunk_count <= 0)
    if index_state == "reindexing":
        return and_(Document.status == "processing", Document.chunk_count > 0)
    return None


@router.post("/documents", status_code=201)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    db: DBSession = Depends(get_db),
    user=Depends(require_auth),
):
    check_rate_limit(request, "upload")
    s = get_settings()
    max_bytes = s.max_upload_mb * 1024 * 1024
    # Read at most one byte past the cap: a client cannot force the API to
    # buffer an arbitrarily large body just because the limit is checked
    # after reading. UploadFile spools large bodies to disk already; this
    # bounds the additional in-memory copy.
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"File exceeds the {s.max_upload_mb} MB upload limit")
    if len(data) < 8:
        raise HTTPException(400, "File is empty or too small to process")
    ftype = parsers.detect_type(file.filename or "", file.content_type or "", data)
    # The parser registry is the hard limit; the configured allow-list may
    # narrow it further (e.g. ALLOWED_EXTENSIONS=txt in a locked-down deploy).
    allowed = {e.strip().lower().lstrip(".") for e in s.allowed_extensions}
    allowed = {"md" if e in ("markdown", "md") else e for e in allowed}
    if ftype not in parsers.PARSERS or ftype not in allowed:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(allowed))}")

    stored, _rel = store_file(data, file.filename or "upload", user.id)
    import uuid as _uuid
    doc = Document(
        id=_uuid.uuid4().hex,
        owner_id=user.id,
        original_filename=(file.filename or "upload")[:255],
        stored_filename=stored,
        content_type=file.content_type or "",
        file_ext=ftype,
        file_size=len(data),
        sha256=parsers.sha256(data),
        status="uploaded",
    )
    doc_id = doc.id
    db.add(doc)
    db.commit()

    # enqueue() creates the queued job row itself and is the single place that
    # guarantees one active job per document.
    enqueue(doc_id, 1)
    return _doc_out(db, doc)


@router.get("/documents", response_model=DocumentListOut)
def list_documents(
    q: str | None = None,
    status: str | None = None,
    index_state: str | None = None,
    collection_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db: DBSession = Depends(get_db),
    user=Depends(require_auth),
):
    # The documents list must work on a database that predates migration 0004.
    # Two independent objects can be absent, and each needs its own guard:
    #
    # * without ``documents.embedding_model`` the entity SELECT itself would
    #   reference a missing column, so only the columns that exist are loaded
    #   and the absent signature is reported as NULL - the unversioned legacy
    #   value, which is what the status service and the readiness probe report
    #   for the same schema;
    # * without ``document_chunks.embedding_model`` (or without the whole
    #   ``document_chunks`` table) the eager ``selectin`` load would reference
    #   it. This response never reads chunks (the counts come from
    #   ``documents.chunk_count``), so the relationship is not loaded at all.
    #
    # A missing ``documents`` table is deliberately not handled: there is
    # nothing to list, and the failure must surface instead of being reported
    # as an empty corpus.
    from sqlalchemy.orm import attributes, load_only, raiseload

    from app.services.schema_check import missing_embedding_identity_columns

    missing = missing_embedding_identity_columns(db.get_bind())
    sql_has_embedding_column = "documents.embedding_model" not in missing
    sql_has_chunk_signature = "document_chunks.embedding_model" not in missing

    query = db.query(Document).filter(Document.owner_id == user.id)
    if not sql_has_embedding_column:
        query = query.options(
            load_only(
                *(
                    getattr(Document, c.key)
                    for c in Document.__mapper__.columns
                    if c.key != "embedding_model"
                )
            )
        )
    if not sql_has_chunk_signature:
        # The relationship is eagerly (``selectin``) loaded by default and this
        # response never reads it, so it must not be loaded here. ``raiseload``
        # rather than ``noload``: an empty list would claim "this document has
        # no chunks", which is exactly the unavailable evidence.
        query = query.options(raiseload(Document.chunks))
    if q:
        query = query.filter(Document.original_filename.ilike(f"%{q[:120]}%"))
    if status:
        query = query.filter(Document.status == status)
    if index_state:
        condition = _index_state_condition(index_state, column_present=sql_has_embedding_column)
        if condition is not None:
            query = query.filter(condition)
    if collection_id:
        col = get_owned_collection(collection_id, db, user)
        qy = (
            db.query(user_collection.c.document_id)
            .filter(user_collection.c.collection_id == col.id)
            .subquery()
        )
        query = query.filter(Document.id.in_(qy.select()))
    # ``Query.count()`` compiles the entity SELECT into its subquery, so it
    # would reference the absent signature column; count the rows directly.
    if sql_has_embedding_column:
        total = query.count()
    else:
        from sqlalchemy import func

        total = query.with_entities(func.count()).scalar() or 0
    docs = query.order_by(Document.created_at.desc()).offset(offset).limit(min(limit, 100)).all()
    if not sql_has_embedding_column:
        # The column does not exist, so no row has a stored signature. Mark the
        # attribute loaded-with-NULL instead of letting a later access trigger
        # a lazy SELECT of the missing column.
        for doc in docs:
            attributes.set_committed_value(doc, "embedding_model", None)
    # One query for the page's latest jobs, so a queued/running re-index (and
    # the last failure) is visible in the list without an N+1 lookup.
    jobs = latest_jobs(db, [d.id for d in docs])
    return DocumentListOut(items=[_doc_out(db, d, jobs.get(d.id)) for d in docs], total=total)


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    doc = get_owned_document(document_id, db, user)
    return _doc_out(db, doc, latest_job(db, doc.id))


@router.get("/documents/{document_id}/status")
def document_status(document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    doc = get_owned_document(document_id, db, user)
    return {
        "id": doc.id,
        "status": doc.status,
        "index_state": index_state(doc),
        "chunk_count": doc.chunk_count,
        "error": doc.error_message,
        "embedding": embedding_health(doc, job=latest_job(db, doc.id)),
    }


@router.get("/documents/{document_id}/embedding-health", response_model=EmbeddingHealthOut)
def document_embedding_health(
    document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)
):
    """Embedding health of one owned document, including its latest job.

    Ownership is enforced like every other document route: another user's id
    is a 404, never a partial disclosure.
    """
    doc = get_owned_document(document_id, db, user)
    return EmbeddingHealthOut(**embedding_health(doc, job=latest_job(db, doc.id)))


@router.post("/documents/{document_id}/reindex", status_code=202, response_model=ReindexStartedOut)
def reindex_document_endpoint(
    document_id: str,
    request: Request,
    db: DBSession = Depends(get_db),
    user=Depends(require_auth),
):
    """Re-embed one owned document into the active vector space.

    The work runs on the existing ingestion worker (no new queue dependency)
    and reuses the pipeline's transactional swap: the previous chunks stay in
    place until the new ones commit, so a failure keeps the last usable index.
    A document can have at most one active job; a second request is refused
    with 409 instead of racing the first one.
    """
    check_rate_limit(request, "upload")
    doc = get_owned_document(document_id, db, user)
    job = active_job(db, doc.id)
    if job is not None:
        raise HTTPException(
            409,
            "A re-index or ingestion is already running for this document.",
        )
    if doc.status == "failed" or int(doc.chunk_count or 0) <= 0:
        # No usable index to replace: a re-index would be a full ingest, and
        # calling it "re-index" would hide that the original file is read
        # again from scratch.
        raise HTTPException(
            400,
            "This document has no usable index. Reprocess it from the original file instead.",
        )
    job_id = enqueue(doc.id, 2)
    if job_id is None:
        raise HTTPException(
            409, "A re-index or ingestion is already running for this document."
        )
    # Re-read the job so the response carries its real (queued) state.
    db.expire(doc)
    started = db.query(IngestionJob).filter(IngestionJob.id == job_id).one_or_none()
    return ReindexStartedOut(
        document_id=doc.id,
        job_id=job_id,
        job_status=started.status if started else "queued",
        embedding=EmbeddingHealthOut(**embedding_health(doc, job=started)),
    )


@router.get("/documents/{document_id}/sources")
def document_sources(document_id: str, limit: int = 50, offset: int = 0, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    doc = get_owned_document(document_id, db, user)
    from app.models.models import DocumentChunk

    total = doc.chunk_count
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index)
        .offset(offset)
        .limit(min(limit, 200))
        .all()
    )
    return {
        "document_id": doc.id,
        "total": total,
        "items": [
            {
                "chunk_id": c.id,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "section": c.section,
                "text": c.text[:600],
            }
            for c in chunks
        ],
    }


@router.post("/documents/{document_id}/reprocess", response_model=DocumentOut)
def reprocess(document_id: str, request: Request, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    check_rate_limit(request, "upload")
    doc = get_owned_document(document_id, db, user)
    # An already indexed document keeps its status: the pipeline marks it
    # "processing" and restores "indexed" if the re-ingest fails, so a failed
    # reprocess never destroys the last usable index.
    if active_job(db, doc.id) is not None:
        raise HTTPException(409, "A re-index or ingestion is already running for this document.")
    if doc.status != "indexed":
        doc.status = "uploaded"
    doc.error_message = ""
    db.commit()
    enqueue(doc.id, 2)
    return _doc_out(db, doc)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    doc = get_owned_document(document_id, db, user)
    # ON DELETE CASCADE removes chunks, jobs and collection links
    db.delete(doc)
    db.commit()
    from app.core.config import get_settings as _gs
    from pathlib import Path as _Path
    import os as _os

    path = _Path(_gs().storage_dir) / "docstore" / doc.owner_id / doc.stored_filename
    try:
        if path.is_file():
            _os.remove(path)
    except OSError:
        pass
    return


# ------------------------------------------------------------ collections


@router.get("/collections", response_model=list[CollectionOut])
def list_collections(db: DBSession = Depends(get_db), user=Depends(require_auth)):
    from app.models.models import Collection, user_collection as dc

    cols = db.query(Collection).filter(Collection.owner_id == user.id).order_by(Collection.created_at).all()
    outs = []
    for c in cols:
        n = db.query(dc.c.document_id).filter(dc.c.collection_id == c.id).count()
        outs.append(CollectionOut(id=c.id, name=c.name, description=c.description, document_count=n))
    return outs


@router.post("/collections", response_model=CollectionOut, status_code=201)
def create_collection(payload: CollectionIn, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    from app.models.models import Collection

    col = Collection(owner_id=user.id, name=payload.name, description=payload.description)
    db.add(col)
    db.commit()
    return CollectionOut(id=col.id, name=col.name, description=col.description, document_count=0)


@router.get("/collections/{collection_id}", response_model=CollectionOut)
def get_collection(collection_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    col = get_owned_collection(collection_id, db, user)
    from app.models.models import user_collection as dc

    n = db.query(dc.c.document_id).filter(dc.c.collection_id == col.id).count()
    return CollectionOut(id=col.id, name=col.name, description=col.description, document_count=n)


@router.patch("/collections/{collection_id}", response_model=CollectionOut)
def update_collection(collection_id: str, payload: CollectionIn, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    col = get_owned_collection(collection_id, db, user)
    col.name, col.description = payload.name, payload.description
    db.commit()
    from app.models.models import user_collection as dc

    n = db.query(dc.c.document_id).filter(dc.c.collection_id == col.id).count()
    return CollectionOut(id=col.id, name=col.name, description=col.description, document_count=n)


@router.delete("/collections/{collection_id}", status_code=204)
def delete_collection(collection_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    col = get_owned_collection(collection_id, db, user)
    db.delete(col)  # association rows cascade; documents remain
    db.commit()
    return


@router.post("/collections/{collection_id}/documents/{document_id}", status_code=200)
def add_document_to_collection(collection_id: str, document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    col, doc = get_owned_collection(collection_id, db, user), get_owned_document(document_id, db, user)
    if doc not in col.documents:
        col.documents.append(doc)
        db.commit()
    return {"collection_id": col.id, "document_ids": [d.id for d in col.documents]}


@router.delete("/collections/{collection_id}/documents/{document_id}", status_code=200)
def remove_document_from_collection(collection_id: str, document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    col, doc = get_owned_collection(collection_id, db, user), get_owned_document(document_id, db, user)
    if doc in col.documents:
        col.documents.remove(doc)
        db.commit()
    return {"collection_id": col.id, "document_ids": [d.id for d in col.documents]}
