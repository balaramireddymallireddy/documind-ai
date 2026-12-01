"""Static deployment invariants that previously broke the documented stack:

- the PostgreSQL driver was missing from every dependency list;
- nginx's default 1 MB body cap rejected uploads below the documented 25 MB;
- the backend healthcheck used the static endpoint instead of readiness;
- the API port was published on all interfaces, bypassing the proxy headers.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_postgres_driver_is_declared_and_installed():
    assert "psycopg" in _read(BACKEND / "pyproject.toml")
    assert "psycopg" in _read(BACKEND / "Dockerfile")


def test_nginx_allows_configured_upload_size():
    conf = _read(FRONTEND / "nginx.conf")
    assert "client_max_body_size 30m;" in conf


def test_nginx_forwards_client_address_and_disables_sse_buffering():
    conf = _read(FRONTEND / "nginx.conf")
    assert "X-Forwarded-For $proxy_add_x_forwarded_for" in conf
    assert "X-Forwarded-Proto $scheme" in conf
    assert "proxy_buffering off;" in conf
    assert "proxy_read_timeout 120s;" in conf


def test_nginx_sets_security_headers():
    conf = _read(FRONTEND / "nginx.conf")
    for header in ("Content-Security-Policy", "X-Content-Type-Options", "Referrer-Policy"):
        assert header in conf


def test_backend_healthcheck_uses_readiness():
    dockerfile = _read(BACKEND / "Dockerfile")
    assert "/api/ready" in dockerfile
    assert "--proxy-headers" in dockerfile


def test_backend_image_owns_the_uploads_volume_mountpoint():
    """A root-owned empty volume would make the non-root app crash at startup."""
    dockerfile = _read(BACKEND / "Dockerfile")
    created = dockerfile.index("mkdir -p /data/uploads")
    chowned = dockerfile.index("chown -R appuser /app /data/uploads")
    user = dockerfile.index("USER appuser")
    assert created < user and chowned < user, "uploads dir must exist and be owned before USER"


def test_backend_runs_uvicorn_as_pid_1():
    """Without exec, SIGTERM goes to sh and uvicorn is SIGKILLed after the grace period."""
    dockerfile = _read(BACKEND / "Dockerfile")
    assert "exec uvicorn app.main:app" in dockerfile
    assert "alembic upgrade head && exec" in dockerfile


def test_frontend_build_is_lockfile_reproducible():
    """`npm ci || npm install` would hide a stale lockfile and fetch new versions."""
    dockerfile = _read(FRONTEND / "Dockerfile")
    assert "RUN npm ci" in dockerfile
    assert "npm ci ||" not in dockerfile


def test_compose_requires_a_database_password_and_loopback_api():
    compose = _read(ROOT / "docker-compose.yml")
    assert "${POSTGRES_PASSWORD:?" in compose
    assert "ENVIRONMENT: production" in compose
    assert "127.0.0.1:8000:8000" in compose


def test_readiness_fails_when_database_is_unavailable(monkeypatch):
    from app.main import readiness

    class UnavailableEngine:
        def connect(self):
            raise RuntimeError("database down")

    monkeypatch.setattr("app.db.session.get_engine", lambda: UnavailableEngine())
    response = readiness(None)
    assert response.status_code == 503
    assert b'"degraded"' in response.body
