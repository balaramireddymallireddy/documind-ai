"""Authentication, ownership, and cross-user access tests."""
def test_register_login_me(client):
    r = client.post("/api/v1/auth/register", json={"email": "t1@example.com", "password": "Password123"})
    assert r.status_code == 201
    tok = r.json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    me = client.get("/api/v1/auth/me", headers=h)
    assert me.status_code == 200 and me.json()["email"] == "t1@example.com"
    login = client.post("/api/v1/auth/login", json={"email": "t1@example.com", "password": "Password123"})
    assert login.status_code == 200
    out = client.post("/api/v1/auth/logout", headers=h)
    assert out.status_code == 200


def test_register_validation(client):
    assert client.post("/api/v1/auth/register", json={"email": "bad", "password": "Password123"}).status_code == 422
    assert client.post("/api/v1/auth/register", json={"email": "x@y.com", "password": "short1"}).status_code == 422
    assert client.post("/api/v1/auth/register", json={"email": "x@y.com", "password": "1234567890"}).status_code == 422


def test_duplicate_register_neutral(client):
    client.post("/api/v1/auth/register", json={"email": "dup@example.com", "password": "Password123"})
    b = client.post("/api/v1/auth/register", json={"email": "dup@example.com", "password": "Password123zz"})
    assert b.status_code == 409


def test_login_generic_failure(client):
    client.post("/api/v1/auth/register", json={"email": "lg@example.com", "password": "Password123"})
    wrong_pw = client.post("/api/v1/auth/login", json={"email": "lg@example.com", "password": "WrongPass123"})
    wrong_email = client.post("/api/v1/auth/login", json={"email": "nope@example.com", "password": "WrongPass123"})
    assert wrong_pw.status_code == wrong_email.status_code == 401


def test_register_audit_event_is_linked_to_the_user(client):
    from app.db.session import get_session_factory
    from app.models.models import AuditEvent

    r = client.post("/api/v1/auth/register", json={"email": "audit-link@example.com", "password": "Password123"})
    assert r.status_code == 201
    uid = r.json()["user"]["id"]
    db = get_session_factory()()
    try:
        event = (
            db.query(AuditEvent)
            .filter(AuditEvent.user_id == uid, AuditEvent.event == "register")
            .one_or_none()
        )
    finally:
        db.close()
    assert event is not None, "register audit event must carry the new user's id"


def test_private_requires_auth(client):
    for path in ["/api/v1/documents", "/api/v1/collections", "/api/v1/conversations", "/api/v1/dashboard"]:
        assert client.get(path).status_code == 401, path
    assert client.get("/api/v1/auth/me").status_code == 401
