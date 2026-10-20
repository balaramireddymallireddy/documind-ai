"""Shared test helpers: upload + wait for indexing."""
import time


def upload_and_wait(client, headers, content: bytes, name="doc.md", timeout=15):
    files = {"file": (name, content, "text/markdown")}
    r = client.post("/api/v1/documents", files=files, headers=headers["headers"])
    assert r.status_code == 201, r.text
    doc_id = r.json()["id"]
    deadline = time.time() + timeout
    st = {}
    while time.time() < deadline:
        st = client.get(f"/api/v1/documents/{doc_id}/status", headers=headers["headers"]).json()
        if st.get("status") in ("indexed", "failed"):
            return doc_id, st
        time.sleep(0.3)
    raise AssertionError("indexing timed out")
