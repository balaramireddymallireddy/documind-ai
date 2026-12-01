from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session as DBSession

from app.api.deps import require_auth
from app.db.session import get_db
from app.models.models import Conversation, Document, Message
from app.services.embedding_status import embedding_readiness
from app.services.model_status import get_settings_public

router = APIRouter(tags=["dashboard"])


@router.get("/dashboard")
def dashboard(db: DBSession = Depends(get_db), user=Depends(require_auth)):
    docs = db.query(Document).filter(Document.owner_id == user.id)
    total = docs.count()
    indexed = docs.filter(Document.status == "indexed").count()
    failed = docs.filter(Document.status == "failed").count()
    processing = docs.filter(Document.status.in_(["uploaded", "processing"])).count()
    chunks = _chunk_total(db, user.id)
    recent_docs = (
        db.query(Document).filter(Document.owner_id == user.id)
        .order_by(Document.created_at.desc()).limit(5).all()
    )
    convs = db.query(Conversation).filter(Conversation.owner_id == user.id)
    recent_convs = convs.order_by(Conversation.updated_at.desc()).limit(5).all()
    last_msgs = (
        db.query(Message).join(Conversation).filter(Conversation.owner_id == user.id)
        .order_by(Message.created_at.desc()).limit(5).all()
    )
    return {
        "documents": {
            "total": total, "indexed": indexed, "failed": failed,
            "pending": processing, "chunks_indexed": chunks,
        },
        "conversations": {"total": convs.count()},
        "recent_documents": [
            {"id": d.id, "name": d.original_filename, "status": d.status,
             "chunk_count": d.chunk_count, "created_at": d.created_at.isoformat()}
            for d in recent_docs
        ],
        "recent_conversations": [
            {"id": c.id, "title": c.title, "updated_at": c.updated_at.isoformat()}
            for c in recent_convs
        ],
        "recent_answers": [
            {"conversation_id": m.conversation_id, "created_at": m.created_at.isoformat(),
             "snippet": m.content[:120], "evidence_sufficient": m.evidence_sufficient}
            for m in last_msgs if m.role == "assistant"
        ],
        "models": get_settings_public(),
        # Which vector space is active, whether the corpus is compatible with
        # it, and how many documents still need a re-index.
        "embeddings": embedding_readiness(db, user.id),
    }


def _chunk_total(db: DBSession, owner_id: str) -> int:
    from app.models.models import DocumentChunk
    from sqlalchemy import func

    return db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.owner_id == owner_id).scalar() or 0


