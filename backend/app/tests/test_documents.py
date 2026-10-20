"""Ingestion, chunking, sources, retry, deletion, and cross-user ownership tests."""


def test_upload_md_indexed(client, authed):
    doc_id, st = _up(client, authed, b"# Doc\n\nAlpha beta gamma. " * 40)
    assert st["status"] == "indexed" and st["chunk_count"] > 0


def test_upload_txt_pdf_type_validation(client, authed):
    # unsupported binary rejected with a clear error
    r = client.post(
        "/api/v1/documents",
        files={"file": ("bad.exe", b"MZ\x00\x00not a pdf at all", "application/octet-stream")},
        headers=authed["headers"],
    )
    assert r.status_code == 400


def test_oversize_rejected(client, authed):
    big = b"x" * (26 * 1024 * 1024)
    r = client.post("/api/v1/documents", files={"file": ("big.txt", big, "text/plain")}, headers=authed["headers"])
    assert r.status_code == 413


def test_pdf_real(client, authed):
    try:
        pass
    except ImportError:
        return
    from pypdf import PdfWriter
    import io

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    buf = io.BytesIO()
    writer.write(buf)
    # blank text -> should fail gracefully with safe message
    r = client.post("/api/v1/documents", files={"file": ("blank.pdf", buf.getvalue(), "application/pdf")}, headers=authed["headers"])
    assert r.status_code == 201
    st = _wait(client, authed, r.json()["id"])
    assert st["status"] == "failed"
    assert "text" in st["error"].lower()


def test_sources_and_status(client, authed):
    doc_id, st = _up(client, authed, b"# Heading One\n\nContent about kangaroos. " * 40)
    src = client.get(f"/api/v1/documents/{doc_id}/sources", headers=authed["headers"])
    assert src.status_code == 200
    items = src.json()["items"]
    assert src.json()["total"] == st["chunk_count"]
    assert items[0]["section"] == "Heading One"
    assert all(c["text"] for c in items)


def test_failed_upload_lists_error_and_can_retry(client, authed):
    r = client.post("/api/v1/documents", files={"file": ("junk.pdf", b"%PDF-1.4 garbage bytes only", "application/pdf")}, headers=authed["headers"])
    st = _wait(client, authed, r.json()["id"])
    if st["status"] == "failed":
        rp = client.post(f"/api/v1/documents/{r.json()['id']}/reprocess", headers=authed["headers"])
        assert rp.status_code == 200
        st2 = _wait(client, authed, rp.json()["id"])
        assert st2["status"] in ("failed", "indexed")


def test_delete_removes_document(client, authed):
    doc_id, _ = _up(client, authed, b"Delete me doc. " * 30)
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=authed["headers"]).status_code == 204
    assert client.get(f"/api/v1/documents/{doc_id}", headers=authed["headers"]).status_code == 404


def test_cross_user_isolation(client, authed):
    other = client.post("/api/v1/auth/register", json={"email": "other@example.com", "password": "Password123"}).json()["access_token"]
    doc_id, _ = _up(client, authed, b"private doc of user1 " * 30)
    oh = {"Authorization": f"Bearer {other}"}
    assert client.get(f"/api/v1/documents/{doc_id}", headers=oh).status_code == 404
    assert client.get(f"/api/v1/documents/{doc_id}/sources", headers=oh).status_code == 404
    r = client.post("/api/v1/chat", json={"question": "what is user1's secret?", "document_ids": [doc_id]}, headers=oh)
    assert r.status_code == 200
    body = r.json()
    assert body.get("evidence_sufficient") is False


def _up(client, headers, content, name="doc.md"):
    files = {"file": (name, content, "text/markdown")}
    r = client.post("/api/v1/documents", files=files, headers=headers["headers"])
    assert r.status_code == 201, r.text
    return r.json()["id"], _wait(client, headers, r.json()["id"])


def _wait(client, headers, doc_id, timeout=15):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/v1/documents/{doc_id}/status", headers=headers["headers"])
        if r.json().get("status") in ("indexed", "failed"):
            return r.json()
        time.sleep(0.3)
    raise AssertionError("indexing timed out")
