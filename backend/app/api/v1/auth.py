from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.api.deps import check_rate_limit, get_current_user
from app.db.session import get_db
from app.models.models import AuditEvent, User
from app.schemas.schemas import LoginIn, RegisterIn, TokenOut, UserOut
from app.security.security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


def _issue(db: DBSession, user: User) -> TokenOut:
    return TokenOut(access_token=create_access_token(user.id), user=UserOut.model_validate(user))


@router.post("/register", response_model=TokenOut, status_code=201)
def register(payload: RegisterIn, request: Request, db: DBSession = Depends(get_db)):
    check_rate_limit(request, "auth")
    if db.query(User).filter(User.email == payload.email).one_or_none():
        # existent-account responses stay neutral; registration failure is logged client-side
        raise HTTPException(status_code=409, detail="Registration not completed with this email address")
    user = User(
        email=payload.email,
        password_hash=hash_password(payload.password),
        display_name=payload.display_name[:120],
    )
    db.add(user)
    db.flush()  # assign the generated id before linking the audit event
    db.add(AuditEvent(user_id=user.id, event="register"))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Registration not completed with this email address")
    return _issue(db, user)


@router.post("/login", response_model=TokenOut)
def login(payload: LoginIn, request: Request, db: DBSession = Depends(get_db)):
    check_rate_limit(request, "auth")
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).one_or_none()
    if not user or not verify_password(payload.password, user.password_hash) or not user.is_active:
        # generic message: never reveal whether an account exists
        raise HTTPException(status_code=401, detail="Invalid email or password")
    db.add(AuditEvent(user_id=user.id, event="login"))
    db.commit()
    return _issue(db, user)


@router.post("/logout")
def logout(user=Depends(get_current_user)):
    # stateless JWT: the client discards the token; token expiry enforces the session
    return {"detail": "Logged out"}


@router.get("/me", response_model=UserOut)
def me(user=Depends(get_current_user)):
    return UserOut.model_validate(user)


@router.get("/bypass-status")
def bypass_status():
    """Public, harmless indicator for the frontend: only the on/off state."""
    from app.core.config import get_settings
    return {"bypass": bool(get_settings().auth_bypass_enabled)}


@router.post("/bypass-token", response_model=TokenOut)
def bypass_token(request: Request, db: DBSession = Depends(get_db)):
    """Development-only: return a session for the synthetic bypass identity.

    Disabled (404) unless AUTH_BYPASS_ENABLED is on; the endpooint itself is
    idempotent — the synthetic user is shared across requests so document
    ownership and chat history stay consistent.
    """
    from app.core.config import get_settings
    from app.api.deps import _dev_bypass_user

    s = get_settings()
    if not s.auth_bypass_enabled or s.is_production:
        raise HTTPException(status_code=404, detail="Not found")
    check_rate_limit(request, "auth")
    user = _dev_bypass_user(db, s)
    return _issue(db, user)
