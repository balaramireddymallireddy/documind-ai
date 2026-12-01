"""Embedding/index status for the signed-in user.

Reports which vector space the application is configured to use, whether the
corpus is compatible with it, and which documents still need a re-index. Only
the caller's own documents are counted; no credentials are exposed.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session as DBSession

from app.api.deps import require_auth
from app.db.session import get_db
from app.services.embedding_status import (
    corpus_index_status,
    embedding_readiness,
    stale_documents,
)

router = APIRouter(tags=["embeddings"])


@router.get("/embeddings/status")
def embedding_status(db: DBSession = Depends(get_db), user=Depends(require_auth)):
    readiness = embedding_readiness(db, user.id)
    return {
        "ready": readiness["ready"],
        "reasons": readiness["reasons"],
        "identity": readiness["identity"],
        "corpus": corpus_index_status(db, user.id),
        "stale_documents": stale_documents(db, user.id),
    }
