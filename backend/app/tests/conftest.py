"""pytest fixtures using the deterministic mock providers and a temp database.

Every pytest run gets its own temporary SQLite database and storage directory,
so runs never see each other's data and the development database (the default
./app/storage/documind.db) is never touched by tests.
"""
import os
import tempfile
import time

import pytest
from fastapi.testclient import TestClient

_TEST_TMPDIR = tempfile.mkdtemp(prefix="documind-tests-")  # unique per pytest run
os.environ.setdefault("ENVIRONMENT", "test")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_TEST_TMPDIR, 'documind-test.db')}"
os.environ["STORAGE_DIR"] = os.path.join(_TEST_TMPDIR, "storage")
os.makedirs(os.environ["STORAGE_DIR"], exist_ok=True)
os.environ["JWT_SECRET"] = "test-secret-not-for-production"
# Tests legitimately upload/ask many times as the same fixture user; the
# 30/min DoS guard would otherwise fail neighbouring tests in the same minute.
for _rl in ("RATE_LIMIT_PER_MINUTE", "UPLOAD_RATE_LIMIT_PER_MINUTE", "CHAT_RATE_LIMIT_PER_MINUTE"):
    os.environ.setdefault(_rl, "10000")

from app.main import app  # noqa: E402
@pytest.fixture(scope="session")
def client():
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
