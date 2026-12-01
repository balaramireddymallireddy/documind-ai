"""pytest fixtures using the deterministic mock providers and a temp database.

Every pytest run gets its own temporary SQLite database and storage directory,
so runs never see each other's data and the development database (the default
./app/storage/documind.db) is never touched by tests.

Set ``DOCUMIND_TEST_DATABASE_URL`` to run the suite against an external,
already-migrated PostgreSQL database instead (used to verify migrations with
``alembic upgrade head`` rather than ``create_all``).

``pg_cluster`` starts a throwaway PostgreSQL server (initdb, Unix socket only,
no TCP) for migration and pgvector tests; it is skipped when the binaries are
not installed.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[2]

_TEST_TMPDIR = tempfile.mkdtemp(prefix="documind-tests-")  # unique per pytest run
os.environ.setdefault("ENVIRONMENT", "test")
_EXTERNAL_DATABASE_URL = os.environ.get("DOCUMIND_TEST_DATABASE_URL", "").strip()
os.environ["DATABASE_URL"] = (
    _EXTERNAL_DATABASE_URL
    if _EXTERNAL_DATABASE_URL
    else f"sqlite:///{os.path.join(_TEST_TMPDIR, 'documind-test.db')}"
)
os.environ["STORAGE_DIR"] = os.path.join(_TEST_TMPDIR, "storage")
os.makedirs(os.environ["STORAGE_DIR"], exist_ok=True)
os.environ["JWT_SECRET"] = "test-secret-not-for-production"
# Tests legitimately upload/ask many times as the same fixture user; the
# 30/min DoS guard would otherwise fail neighbouring tests in the same minute.
for _rl in ("RATE_LIMIT_PER_MINUTE", "UPLOAD_RATE_LIMIT_PER_MINUTE", "CHAT_RATE_LIMIT_PER_MINUTE"):
    os.environ.setdefault(_rl, "10000")

from app.main import app


def _require_empty_external_database() -> None:
    """Fail fast when an external test database is not fresh.

    The SQLite path creates a new temporary file per run, but
    ``DOCUMIND_TEST_DATABASE_URL`` is reused between runs. Tests register fixed
    accounts (``u1@example.com`` and others), so a second run against the same
    database fails with unrelated-looking ``KeyError: 'access_token'`` errors.
    Abort with the actual cause instead of leaving 26 misleading failures.
    """
    if not _EXTERNAL_DATABASE_URL:
        return
    from sqlalchemy import inspect, text

    from app.db.session import get_engine

    engine = get_engine()
    if "users" not in inspect(engine).get_table_names():
        pytest.exit(
            "DOCUMIND_TEST_DATABASE_URL has no schema. Run `alembic upgrade head` "
            "on that database first.",
            returncode=1,
        )
    with engine.connect() as conn:
        users = conn.execute(text("SELECT count(*) FROM users")).scalar()
    if users:
        pytest.exit(
            f"DOCUMIND_TEST_DATABASE_URL already contains {users} user(s). The suite "
            "seeds fixed accounts and needs an empty, freshly migrated database: "
            "create a new database for every run.",
            returncode=1,
        )


@pytest.fixture(scope="session")
def client():
    _require_empty_external_database()
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def authed(client):
    email = "u1@example.com"
    pw = "Password123"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": pw, "display_name": "U1"})
    if r.status_code == 409:
        r = client.post("/api/v1/auth/login", json={"email": email, "password": pw})
    token = r.json()["access_token"]
    return {"email": email, "password": pw, "headers": {"Authorization": f"Bearer {token}"}}


def wait_indexed(client, headers, doc_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/v1/documents/{doc_id}/status", headers=headers)
        if r.json().get("status") in ("indexed", "failed"):
            return r.json()
        time.sleep(0.3)
    raise AssertionError("indexing did not finish in time")


def indexed_doc(client, headers, content: bytes, name="doc.md"):
    files = {"file": (name, content, "text/markdown")}
    r = client.post("/api/v1/documents", files=files, headers=headers)
    assert r.status_code == 201, r.text
    doc_id = r.json()["id"]
    st = wait_indexed(client, headers, doc_id)
    return doc_id, st


# --------------------------------------------------------- disposable Postgres
def _pg_tool(name: str) -> str | None:
    pg_config = shutil.which("pg_config")
    if not pg_config:
        return None
    try:
        bindir = subprocess.check_output([pg_config, "--bindir"], text=True).strip()
    except subprocess.CalledProcessError:
        return None
    tool = Path(bindir) / name
    return str(tool) if tool.exists() else None


def pgvector_installed() -> bool:
    """True when the local PostgreSQL has the pgvector extension files."""
    pg_config = shutil.which("pg_config")
    if not pg_config:
        return False
    try:
        sharedir = subprocess.check_output([pg_config, "--sharedir"], text=True).strip()
    except subprocess.CalledProcessError:
        return False
    return (Path(sharedir) / "extension" / "vector.control").exists()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pg_env() -> dict:
    env = dict(os.environ)
    # initdb/pg_ctl refuse to start with an invalid/absent locale on macOS.
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    return env


def run_alembic(url: str, *args: str, **env_extra: str) -> subprocess.CompletedProcess:
    """Run the project's Alembic CLI against ``url`` (never the dev database)."""
    env = _pg_env()
    env.update(
        DATABASE_URL=url,
        ENVIRONMENT="test",
        JWT_SECRET="test-secret-not-for-production",
        EMBEDDING_DIMENSIONS="256",
    )
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


class PgCluster:
    def __init__(self, root: Path, socket_dir: Path, port: int):
        self.root = root
        self.socket_dir = socket_dir
        self.port = port

    def url(self, database: str) -> str:
        return (
            f"postgresql+psycopg://postgres@/{database}"
            f"?host={self.socket_dir}&port={self.port}"
        )

    def psql(self, *args: str, database: str = "postgres") -> subprocess.CompletedProcess:
        return subprocess.run(
            [_pg_tool("psql"), "-h", str(self.socket_dir), "-p", str(self.port),
             "-U", "postgres", "-d", database, "-v", "ON_ERROR_STOP=1", *args],
            capture_output=True, text=True, env=_pg_env(), timeout=60, check=False,
        )

    def create_database(self, name: str) -> None:
        result = self.psql("-c", f'CREATE DATABASE "{name}"')
        assert result.returncode == 0, result.stderr

    def upgrade(self, database: str, target: str = "head") -> subprocess.CompletedProcess:
        return run_alembic(self.url(database), "upgrade", target)


@pytest.fixture(scope="session")
def pg_cluster(tmp_path_factory):
    initdb, pg_ctl = _pg_tool("initdb"), _pg_tool("pg_ctl")
    if not initdb or not pg_ctl:
        pytest.skip("PostgreSQL binaries are not installed in this environment")
    root = tmp_path_factory.mktemp("pg-cluster")
    # PostgreSQL limits the Unix-socket path (104 bytes); pytest's tmp dir is
    # too deep, so the socket lives in a short /tmp directory.
    socket_dir = Path(tempfile.mkdtemp(prefix="dm-pg-"))
    data = root / "data"
    subprocess.run(
        [initdb, "-D", str(data), "-U", "postgres", "--auth=trust",
         "--locale=C", "--encoding=UTF8"],
        check=True, capture_output=True, text=True, env=_pg_env(), timeout=120,
    )
    port = _free_port()
    with (data / "postgresql.conf").open("a") as fh:
        fh.write(
            "\nlisten_addresses = ''\n"
            f"unix_socket_directories = '{socket_dir}'\n"
            f"port = {port}\n"
            "fsync = off\n"
            "full_page_writes = off\n"
        )
    started = subprocess.run(
        [pg_ctl, "-D", str(data), "-l", str(root / "server.log"), "-w", "start"],
        capture_output=True, text=True, env=_pg_env(), timeout=120, check=False,
    )
    if started.returncode != 0:
        log = (root / "server.log").read_text(errors="replace") if (root / "server.log").exists() else ""
        shutil.rmtree(socket_dir, ignore_errors=True)
        pytest.fail(f"temporary PostgreSQL did not start:\n{started.stderr}\n{log}")
    cluster = PgCluster(root, socket_dir, port)
    try:
        yield cluster
    finally:
        subprocess.run(
            [pg_ctl, "-D", str(data), "-m", "immediate", "-w", "stop"],
            capture_output=True, text=True, env=_pg_env(), timeout=120, check=False,
        )
        shutil.rmtree(socket_dir, ignore_errors=True)
