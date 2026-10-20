"""Password hashing, JWT tokens, and a simple in-process rate limiter."""
import threading
import time
from collections import defaultdict, deque

import jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.models.models import User

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(password, hashed)
    except Exception:
        return False


def create_access_token(user_id: str) -> str:
    s = get_settings()
    from datetime import datetime, timedelta, timezone
    payload = {
        "sub": user_id,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=s.access_token_expire_minutes),
    }
    return jwt.encode(payload, s.jwt_secret, algorithm=s.jwt_algorithm)


def decode_token(token: str) -> str | None:
    s = get_settings()
    try:
        payload = jwt.decode(token, s.jwt_secret, algorithms=[s.jwt_algorithm])
        return payload.get("sub")
    except jwt.PyJWTError:
        return None


def get_user(db: DBSession, user_id: str) -> User | None:
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id, User.is_active.is_(True)).one_or_none()


class RateLimiter:
    """Sliding-window limiter keyed by (bucket, key)."""

    def __init__(self) -> None:
        self._hits: dict[tuple, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, bucket: str, key: str, limit: int | None = None) -> bool:
        limit = limit or get_settings().rate_limit_per_minute
        now = time.monotonic()
        with self._lock:
            hits = self._hits[(bucket, key)]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True


rate_limiter = RateLimiter()
