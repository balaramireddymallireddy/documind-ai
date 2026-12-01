"""RAG behaviour tests: grounded answers, citations, refusals, persistence."""


def test_grounded_answer_with_citation(client, authed):
    doc_id, st = _up(
        client, authed,
        b"# Quarterly Report\n\nTotal revenue for 2025 was 4.2 million euros. The CFO signed it on March 2nd. " * 10,
        name="report.md",
    )
    assert st["status"] == "indexed"
    r = client.post("/api/v1/chat", json={"question": "What was the total revenue in 2025?", "document_ids": [doc_id]}, headers=authed["headers"])
    assert r.status_code == 200
    body = r.json()
    assert body["evidence_sufficient"] is True
    assert "4.2 million euros" in body["content"]
    assert body["citations"], "expected at least one citation"
    cite = body["citations"][0]
    assert cite["document_name"] == "report.md"
    assert "4.2 million" in cite["excerpt"]


def test_insufficient_evidence_refusal(client, authed):
    doc_id, _ = _up(client, authed, b"# Nothing here\n\nOnly lorem ipsum filler. " * 20)
    r = client.post("/api/v1/chat", json={"question": "What is the company's annual revenue?", "document_ids": [doc_id]}, headers=authed["headers"])
    body = r.json()
    assert body["evidence_sufficient"] is False


def test_conversation_persistence(client, authed):
    doc_id, _ = _up(client, authed, b"# Notes\n\nParis hosted the 2024 conference. It lasted three days. " * 10)
    r1 = client.post("/api/v1/chat", json={"question": "Where was the 2024 conference held?", "document_ids": [doc_id]}, headers=authed["headers"])
    conv_id = r1.json()["conversation_id"]
    msgs = client.get(f"/api/v1/conversations/{conv_id}/messages", headers=authed["headers"]).json()
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
    assert client.get(f"/api/v1/conversations/{conv_id}", headers=authed["headers"]).status_code == 200


def test_cross_user_conversation_denied(client, authed):
    other = client.post("/api/v1/auth/register", json={"email": "cv@example.com", "password": "Password123"}).json()["access_token"]
    r1 = client.post("/api/v1/chat", json={"question": "hi"}, headers=authed["headers"])
    conv_id = r1.json()["conversation_id"]
    oh = {"Authorization": f"Bearer {other}"}
    assert client.get(f"/api/v1/conversations/{conv_id}/messages", headers=oh).status_code == 404
    assert client.delete(f"/api/v1/conversations/{conv_id}", headers=oh).status_code == 404


def _sse_payload(text: str, event: str) -> dict:
    import json

    for block in text.split("\n\n"):
        if f"event: {event}" not in block:
            continue
        data = next(line for line in block.split("\n") if line.startswith("data:"))
        return json.loads(data[len("data:"):])
    raise AssertionError(f"missing SSE event {event}")


def test_streaming_chat_with_citation_validation(client, authed):
    doc_id, _ = _up(client, authed, b"# Space facts\n\nMars has two moons, Phobos and Deimos. " * 10)
    r = client.post("/api/v1/chat", json={"question": "how many moons does Mars have?", "document_ids": [doc_id], "stream": True}, headers=authed["headers"])
    assert r.status_code == 200
    text = r.text
    assert "event: metadata" in text and "event: done" in text
    assert "moon" in text.lower()

    # The streamed answer must be persisted, and the done event must carry the
    # assistant message id so the UI can offer feedback/retry controls.
    done = _sse_payload(text, "done")
    assert done.get("message_id")
    conv_id = _sse_payload(text, "metadata")["conversation_id"]
    msgs = client.get(f"/api/v1/conversations/{conv_id}/messages", headers=authed["headers"]).json()
    assert len(msgs) == 2
    assert msgs[1]["id"] == done["message_id"]
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == done["answer"]
    assert msgs[1]["citations"] == done["citations"]


def _up(client, headers, content, name="doc.md"):
    files = {"file": (name, content, "text/markdown")}
    r = client.post("/api/v1/documents", files=files, headers=headers["headers"])
    assert r.status_code == 201
    import time

    deadline, did = time.time() + 15, r.json()["id"]
    while time.time() < deadline:
        st = client.get(f"/api/v1/documents/{did}/status", headers=headers["headers"]).json()
        if st.get("status") in ("indexed", "failed"):
            break
        time.sleep(0.3)
    return did, st
