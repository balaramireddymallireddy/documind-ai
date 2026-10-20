"""AUTH_BYPASS_ENABLED development-only authentication bypass.

Default is off everywhere, including tests; bypass-enabled tests flip the
settings attribute explicitly and flush it back afterwards. Production
refusal and cross-user isolation are covered here and by existing suites.
"""
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings, validate_settings
from app.main import app


@pytest.fixture
def bypass_on(client):
    s = get_settings()
    prev = s.auth_bypass_enabled
    s.auth_bypass_enabled = True
    yield s
    s.auth_bypass_enabled = prev


def test_bypass_flag_default_off():
    assert get_settings().auth_bypass_enabled is False


def test_production_startup_refused_with_bypass(monkeypatch):
    fake = type("S", (object,), {})()
    from app.core.config import Settings
    prod = Settings(environment="production", jwt_secret="x" * 24,
                    database_url="postgresql+psycopg://u:p@h:5432/d",
                    auth_bypass_enabled=True,
                    llm_provider="mock", llm_base_url="")
    with pytest.raises(RuntimeError) as ei:
        validate_settings(prod)
    assert "AUTH_BYPASS_ENABLED" in str(ei.value)


def test_endpoints_404_when_bypass_disabled(client):
    assert client.get("/api/v1/auth/bypass-status").json()["bypass"] is False
    assert client.post("/api/v1/auth/bypass-token").status_code == 404


def test_bypass_serves_without_credentials(bypass_on, client):
    r = client.get("/api/v1/auth/me")  # no Authorization header at all
    assert r.status_code == 200
    assert r.json()["email"] == get_settings().auth_bypass_user_email


def test_bypass_identity_is_consistent_across_requests(bypass_on, client):
    files = {"file": ("bypypass-doc.txt", b"Aurora revenue 2024: GBP 684,275.", "text/plain")}
    r = client.post("/api/v1/documents", files=files)
    assert r.status_code == 201
    doc_id = r.json()["id"]
    # a second, headerless request sees the same document
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 200
    docs = client.get("/api/v1/documents").json()["items"]
    assert len([d for d in docs if d["original_filename"] == "bypypass-doc.txt"]) == 1


def test_bypass_token_endpoint_issues_consistent_session(bypass_on, client):
    t1 = client.post("/api/v1/auth/bypass-token").json()
    t2 = client.post("/api/v1/auth/bypass-token").json()
    assert t1["access_token"] and t2["access_token"]
    assert t1["user"]["email"] == t2["user"]["email"] == get_settings().auth_bypass_user_email


def test_chat_works_under_bypass(bypass_on, client):
    import time as _time
    files = {"file": ("byp-doc2.txt", b"Zeppelin fee is GBP 9.", "text/plain")}
    doc_id = client.post("/api/v1/documents", files=files).json()["id"]
    deadline = _time.time() + 15
    while _time.time() < deadline:
        st = client.get(f"/api/v1/documents/{doc_id}/status").json().get("status")
        if st in ("indexed", "failed"):
            break
        _time.sleep(0.3)
    assert st in ("indexed", "failed")
    r = client.post("/api/v1/chat", json={"question": "What is the zeppelin fee?"})
    assert r.status_code == 200
    body = r.json()
    assert body["evidence_sufficient"] is True
    assert any(c["document_name"] == "byp-doc2.txt" for c in body["citations"])


def test_bypass_user_isolated_from_other_accounts(client, authed):
    # a regular account uploads its own doc BEFORE bypass is enabled
    files = {"file": ("other-user-doc.txt", b"Private data of user one.", "text/plain")}
    other_id = client.post("/api/v1/documents", files=files, headers=authed["headers"]).json()["id"]
    s = get_settings()
    s.auth_bypass_enabled = True
    try:
        # headerless request = bypass identity; the other user's doc is invisible
        docs = client.get("/api/v1/documents").json()["items"]
        assert all(d["id"] != other_id for d in docs)
        files2 = {"file": ("byp-doc3.txt", b"Only for the bypass identity.", "text/plain")}
        byp_id = client.post("/api/v1/documents", files=files2).json()["id"]
    finally:
        s.auth_bypass_enabled = False
    # with bypass off again, the real user must still not see bypass documents
    assert client.get(f"/api/v1/documents/{byp_id}", headers=authed["headers"]).status_code == 404


def test_bypass_disabled_restores_normal_auth(bypass_on, client):
    s = get_settings()
    s.auth_bypass_enabled = False
    try:
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.post("/api/v1/auth/bypass-token").status_code == 404
    finally:
        s.auth_bypass_enabled = True
    # re-enabled: bypass works again mid-session, no restart needed
    assert client.get("/api/v1/auth/me").status_code == 200


def test_normal_registration_login_untouched(authed, client):
    # re-login with real credentials still works while bypass is off (default)
    s = get_settings()
    prev = s.auth_bypass_enabled
    s.auth_bypass_enabled = False
    try:
        r = client.post("/api/v1/auth/login", json={"email": authed["email"], "password": authed["password"]})
        assert r.status_code == 200
        assert r.json()["access_token"]
        assert client.get("/api/v1/auth/me").headers.get("WWW-Authenticate") or client.get("/api/v1/auth/me").status_code == 401
    finally:
        s.auth_bypass_enabled = prev
