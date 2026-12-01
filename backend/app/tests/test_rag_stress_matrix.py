"""End-to-end RAG stress matrix through the real HTTP API.

The synthetic corpus in ``evaluation/stress_dataset/stress-v1.json`` is
uploaded through ``POST /documents`` (real parsing, chunking, embedding,
indexing) and every labelled case is asked through ``POST /chat``. Each case
declares explicit expected behaviour — answerable or not, the facts that must
and must not appear, and which documents may be cited — so a test can only
pass by producing the labelled behaviour, never merely a non-empty answer.

The corpus is synthetic and privacy-safe; the module uses its own account so it
cannot interfere with the other suites' retrieval assertions.
"""
import json

import pytest

from app.evaluation.stress import document_filenames, load_stress_dataset

from .conftest import indexed_doc

DOCS, CASES = load_stress_dataset()
FILENAMES = document_filenames()
FILENAME_TO_NAME = {v: k for k, v in FILENAMES.items()}

REQUIRED_CATEGORIES = {
    "factual",
    "table",
    "list",
    "heading",
    "adjacent-sentence",
    "document",
    "multi-document",
    "conflict",
    "calculation",
    "missing-evidence",
    "similar-names",
    "irrelevant-competitor",
    "prompt-injection",
}


@pytest.fixture(scope="module")
def stress_user(client):
    email = "stress-rag@example.com"
    r = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "Password123", "display_name": "Stress RAG"},
    )
    if r.status_code == 409:
        r = client.post("/api/v1/auth/login", json={"email": email, "password": "Password123"})
    assert r.status_code in (200, 201), r.text
    return {"email": email, "headers": {"Authorization": f"Bearer {r.json()['access_token']}"}}


@pytest.fixture(scope="module")
def corpus(client, stress_user):
    """Upload the corpus through the API; returns logical name -> document id."""
    mapping = {}
    for doc in DOCS:
        doc_id, status = indexed_doc(
            client, stress_user["headers"], doc["content"].encode(), FILENAMES[doc["name"]]
        )
        assert status["status"] == "indexed", status
        mapping[doc["name"]] = doc_id
    return mapping


def _ask(client, user, question, **extra):
    body = {"question": question, "model": "deterministic", **extra}
    r = client.post("/api/v1/chat", json=body, headers=user["headers"])
    assert r.status_code == 200, r.text
    return r.json()


def _sse_events(text: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        lines = block.split("\n")
        event = next((l[len("event: "):] for l in lines if l.startswith("event: ")), "")
        data = next((l[len("data: "):] for l in lines if l.startswith("data: ")), "")
        if event and data:
            out.setdefault(event, []).append(json.loads(data))
    return out


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_stress_case_through_chat_api(client, stress_user, corpus, case):
    expected = case["expect"]
    out = _ask(client, stress_user, case["question"])
    content = out["content"]
    meta = out["retrieval_meta"]
    citations = out["citations"]

    assert out["evidence_sufficient"] is expected.get("answerable", True), (
        f"{case['id']}: evidence_sufficient={out['evidence_sufficient']} "
        f"but answerable={expected.get('answerable', True)}; answer={content!r}"
    )
    for needle in expected.get("contains", []):
        assert needle.lower() in content.lower(), (
            f"{case['id']}: expected {needle!r} in answer {content!r}"
        )
    for needle in expected.get("not_contains", []):
        assert needle.lower() not in content.lower(), (
            f"{case['id']}: forbidden {needle!r} appears in answer {content!r}"
        )
    if "min_citations" in expected:
        assert len(citations) >= expected["min_citations"], content
    if "max_citations" in expected:
        assert len(citations) <= expected["max_citations"], content

    cited_doc_ids = {c["document_id"] for c in citations}
    for name in expected.get("cited_documents", []):
        assert corpus[name] in cited_doc_ids, f"{case['id']}: {name} not cited"

    # Every citation must resolve to a source that was really retrieved, and
    # its metadata must survive retrieval -> answer -> API unchanged.
    passages = meta["passages"]
    retrieved = {p["chunk_id"]: p for p in passages}
    assert passages, f"{case['id']}: no passages were returned"
    for cite in citations:
        assert cite["chunk_id"] in retrieved, f"{case['id']}: orphan citation {cite['chunk_id']}"
        source = retrieved[cite["chunk_id"]]
        assert cite["document_id"] == source["document_id"]
        assert cite["document_name"] == source["document_name"]
        assert cite["document_name"] in FILENAME_TO_NAME
        assert cite["page_number"] == source["page_number"]
        assert cite["section"] == source["section"]
        assert cite["excerpt"]
        assert 1 <= cite["src_index"] <= len(passages)
        assert passages[cite["src_index"] - 1]["chunk_id"] == cite["chunk_id"]

    # Raw markers are never shown to the reader; sources are the citation list.
    assert "[src:" not in content
    assert "ANSWER_INSUFFICIENT_EVIDENCE" not in content
    assert meta["generation_mode"] == "deterministic"


def test_streaming_chat_reports_the_same_grounding(client, stress_user, corpus):
    r = client.post(
        "/api/v1/chat",
        json={
            "question": "What is the equipment budget for the Atlas Programme?",
            "model": "deterministic",
            "stream": True,
        },
        headers=stress_user["headers"],
    )
    assert r.status_code == 200
    events = _sse_events(r.text)
    assert "metadata" in events and "done" in events
    metadata = events["metadata"][0]
    done = events["done"][0]
    retrieved = {p["chunk_id"] for p in metadata["sources"]}
    assert done["generation_mode"] == "deterministic"
    assert "£310,000" in done["answer"]
    assert done["citations"], "a grounded streamed answer must carry citations"
    for cite in done["citations"]:
        assert cite["chunk_id"] in retrieved
    assert done["message_id"]


def test_metadata_names_the_document_that_holds_the_fact(client, stress_user, corpus):
    out = _ask(client, stress_user, "Which document states the reference code HEL-2019-0442?")
    assert out["evidence_sufficient"] is True
    assert "helios-notes.txt" in out["content"]
    assert [c["document_name"] for c in out["citations"]] == ["stress-helios-notes.txt"]
    assert out["citations"][0]["document_id"] == corpus["helios-notes"]


def test_every_case_declares_explicit_expectations():
    assert len(CASES) >= 20
    assert {c["category"] for c in CASES} >= REQUIRED_CATEGORIES
    for case in CASES:
        expected = case["expect"]
        assert isinstance(expected.get("answerable"), bool), case["id"]
        if expected["answerable"]:
            assert expected.get("contains"), f"{case['id']} must name expected facts"
            assert case.get("relevant"), f"{case['id']} must label its evidence"
            assert expected.get("min_citations", 0) >= 1, case["id"]
        else:
            assert expected.get("max_citations") == 0, case["id"]
            assert expected.get("contains"), f"{case['id']} must state the refusal behaviour"
        for rel in case.get("relevant") or []:
            assert rel["document"] in FILENAMES, case["id"]
            assert rel["anchor"].strip(), case["id"]
