from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session as DBSession

from app.api.deps import check_rate_limit, get_owned_collection, get_owned_document, require_auth
from app.core.config import get_settings
from app.db.session import get_db
from app.ingestion import parsers
from app.ingestion.pipeline import enqueue, store_file
from app.models.models import Document, user_collection
from app.schemas.schemas import CollectionIn, CollectionOut, DocumentListOut, DocumentOut

router = APIRouter(tags=["documents"])


def _doc_out(db: DBSession, doc: Document) -> DocumentOut:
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
        collection_ids=[c.id for c in doc.collections],
        created_at=doc.created_at.isoformat() if doc.created_at else None,
    )


@router.post("/documents", status_code=201)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    db: DBSession = Depends(get_db),
    user=Depends(require_auth),
):
    check_rate_limit(request, "upload")
    s = get_settings()
    data = await file.read()
    max_bytes = s.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(413, f"File exceeds the {s.max_upload_mb} MB upload limit")
    if len(data) < 8:
        raise HTTPException(400, "File is empty or too small to process")
    ftype = parsers.detect_type(file.filename or "", file.content_type or "", data)
    if ftype not in parsers.PARSERS:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(s.allowed_extensions)}")

    from app.models.models import IngestionJob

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

    job = IngestionJob(document_id=doc_id)
    db.add(job)
    db.commit()
    enqueue(doc_id, 1)
    return _doc_out(db, doc)


@router.get("/documents", response_model=DocumentListOut)
def list_documents(
    q: str | None = None,
    status: str | None = None,
    collection_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db: DBSession = Depends(get_db),
    user=Depends(require_auth),
):
    query = db.query(Document).filter(Document.owner_id == user.id)
    if q:
        query = query.filter(Document.original_filename.ilike(f"%{q[:120]}%"))
    if status:
        query = query.filter(Document.status == status)
    if collection_id:
        col = get_owned_collection(collection_id, db, user)
        qy = (
            db.query(user_collection.c.document_id)
            .filter(user_collection.c.collection_id == col.id)
            .subquery()
        )
        query = query.filter(Document.id.in_(qy.select()))
    total = query.count()
    docs = query.order_by(Document.created_at.desc()).offset(offset).limit(min(limit, 100)).all()
    return DocumentListOut(items=[_doc_out(db, d) for d in docs], total=total)


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    return _doc_out(db, get_owned_document(document_id, db, user))


@router.get("/documents/{document_id}/status")
def document_status(document_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    doc = get_owned_document(document_id, db, user)
    return {"id": doc.id, "status": doc.status, "chunk_count": doc.chunk_count, "error": doc.error_message}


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
