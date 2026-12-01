from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.db.session import get_db
from app.models.models import Collection, Conversation, Document
from app.security.security import decode_token, get_user, rate_limiter

bearer = HTTPBearer(auto_error=False)


def get_client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def check_rate_limit(request: Request, bucket: str) -> None:
    key = get_client_ip(request)
    s = get_settings()
    limits = {
        "auth": s.rate_limit_per_minute,
        "upload": s.upload_rate_limit_per_minute,
        "chat": s.chat_rate_limit_per_minute,
        "evaluation": s.evaluation_rate_limit_per_minute,
    }
    if not rate_limiter.check(bucket, key, limits.get(bucket, s.rate_limit_per_minute)):
        raise HTTPException(status_code=429, detail="Too many requests, slow down.")


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: DBSession = Depends(get_db),
):
    s = get_settings()
    if s.auth_bypass_enabled:
        # Explicit development-only bypass: one consistent synthetic identity
        # for every request, so ownership, chat history and retrieval filters
        # stay coherent. All authorization code below remains untouched.
        return _dev_bypass_user(db, s)
    if creds is None or not creds.credentials:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    user_id = decode_token(creds.credentials)
    user = get_user(db, user_id or "")
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired credentials")
    return user


def _dev_bypass_user(db: DBSession, s) :
    from app.security.security import hash_password
    from app.models.models import User

    user = db.query(User).filter(User.email == s.auth_bypass_user_email).one_or_none()
    if user:
        return user
    user = User(
        email=s.auth_bypass_user_email,
        password_hash=hash_password("dev-bypass-password-not-for-login"),
        display_name=s.auth_bypass_display_name,
    )
    db.add(user)
    db.commit()
    return user


def require_auth(user=Depends(get_current_user)):
    return user


def get_owned_document(document_id: str, db: DBSession, user) -> Document:
    doc = db.query(Document).filter(Document.id == document_id, Document.owner_id == user.id).one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


def get_owned_collection(collection_id: str, db: DBSession, user) -> Collection:
    col = db.query(Collection).filter(Collection.id == collection_id, Collection.owner_id == user.id).one_or_none()
    if not col:
        raise HTTPException(status_code=404, detail="Collection not found")
    return col


def get_owned_conversation(conversation_id: str, db: DBSession, user) -> Conversation:
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conversation_id, Conversation.owner_id == user.id)
        .one_or_none()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv
