"""Integration tests for the deterministic answer engine.

These exercise the engine through the real retrieval pipeline and the chat
API (database, chunking, citation validation, generation modes) with fixed
fixtures and no network calls.
"""
import pytest

from app.core.config import get_settings
from app.rag.pipeline import (
    Passage,
    answer_question,
    generate_grounded,
    validate_citations,
)
from app.services import opencode as oc

from .conftest import indexed_doc

AURORA = (
    "# Project Aurora — quarterly status report\n"
    "Financials. The total budget approved for Project Aurora is £417,250.\n"
    "Staffing. Two engineers joined in September; one contractor continues.\n"
)

BETA = (
    "# Project Beta — annual report\n"
    "Financials. The total budget approved for Project Beta is £512,000.\n"
)

NOISE = (
    "# Office bulletin\n"
    "The canteen will switch to oat milk starting Monday. " * 12
    + "Remember to water the office fern twice a week. " * 12
)


@pytest.fixture(scope="module")
def det_user(client):
    """A dedicated user for these tests.

    The shared ``authed`` fixture is used by other modules that assert on
    retrieval ranking over a corpus they build themselves, so this module
    keeps its documents in a separate account.
    """
    email = "deterministic-rag@example.com"
    r = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "Password123", "display_name": "DetRAG"},
    )
    if r.status_code == 409:
        r = client.post("/api/v1/auth/login", json={"email": email, "password": "Password123"})
    assert r.status_code in (200, 201), r.text
    return {"email": email, "headers": {"Authorization": f"Bearer {r.json()['access_token']}"}}


def _answer(email: str, question: str, document_ids=None):
    from app.db.session import get_session_factory
    from app.models.models import User

    db = get_session_factory()()
    try:
        uid = db.query(User).filter(User.email == email).first().id
        return answer_question(db, uid, question, document_ids=document_ids)
    finally:
        db.close()


# --- 4. an older document is still found after several newer uploads -----------

def test_older_document_is_still_answered_after_newer_uploads(client, det_user):
    old_id, _ = indexed_doc(client, det_user["headers"], AURORA.encode(), "aurora-report.md")
    for i in range(3):
        indexed_doc(client, det_user["headers"], NOISE.encode(), f"bulletin-{i}.md")

    res = _answer(det_user["email"], "What is the total budget for Project Aurora?")
    assert res.evidence_sufficient, res.answer
    assert "417,250" in res.answer
    assert [c["document_id"] for c in res.citations] == [old_id]
    assert res.citations[0]["document_name"] == "aurora-report.md"


# --- 5. a comparison across two documents --------------------------------------

def test_comparison_across_two_documents(client, det_user):
    indexed_doc(client, det_user["headers"], AURORA.encode(), "aurora-report.md")
    indexed_doc(client, det_user["headers"], BETA.encode(), "beta-report.md")

    res = _answer(det_user["email"], "Which is larger, the Aurora budget or the Beta budget?")
    assert res.evidence_sufficient, res.answer
    assert "512,000" in res.answer and "417,250" in res.answer
    assert len({c["document_id"] for c in res.citations}) == 2, res.citations


# --- 6. a percentage change from two verified values ---------------------------

def test_percentage_change_across_two_documents(client, det_user):
    indexed_doc(
        client, det_user["headers"],
        b"# Annual report 2024\nTotal revenue for 2024 was 120 million euros.\n",
        "annual-2024.md")
    indexed_doc(
        client, det_user["headers"],
        b"# Annual report 2025\nTotal revenue for 2025 was 150 million euros.\n",
        "annual-2025.md")

    res = _answer(det_user["email"], "What was the percentage change in total revenue from 2024 to 2025?")
    assert res.evidence_sufficient, res.answer
    assert "25%" in res.answer
    assert "120 million euros" in res.answer
    assert "150 million euros" in res.answer


# --- 7. a calculation with a missing input is refused --------------------------

def test_calculation_with_missing_input_is_refused(client, det_user):
    doc_id, _ = indexed_doc(
        client, det_user["headers"],
        b"# Annual report 2025\nTotal revenue for 2025 was 150 million euros.\n",
        "annual-2025.md")

    # Scoped to this document: the 2024 report is deliberately absent.
    res = _answer(det_user["email"],
                  "What was the percentage change in total revenue from 2024 to 2025?",
                  document_ids=[doc_id])
    assert not res.evidence_sufficient, res.answer
    assert res.citations == []
    assert "2024" in res.answer  # the engine says what is missing


# --- 8. conflicting values are reported with both sources ----------------------

def test_conflicting_values_are_reported_with_both_sources(client, det_user):
    v1_id, _ = indexed_doc(
        client, det_user["headers"],
        b"# Project Aurora v1\nThe total budget approved for Project Aurora is 417,250 euros.\n",
        "aurora-v1.md")
    v2_id, _ = indexed_doc(
        client, det_user["headers"],
        b"# Project Aurora v2\nThe total budget approved for Project Aurora is 512,000 euros.\n",
        "aurora-v2.md")

    res = _answer(det_user["email"], "What is the total budget for Project Aurora?",
                  document_ids=[v1_id, v2_id])
    assert res.evidence_sufficient, res.answer
    assert "417,250" in res.answer
    assert "512,000" in res.answer
    assert len({c["document_id"] for c in res.citations}) == 2, res.citations


# --- 10. no supporting evidence -------------------------------------------------

def test_question_without_supporting_evidence_is_refused(client, det_user):
    indexed_doc(client, det_user["headers"], AURORA.encode(), "aurora-report.md")
    res = _answer(det_user["email"], "What was the shrimp count on the space station?")
    assert not res.evidence_sufficient, res.answer
    assert res.citations == []


# --- 11. document and user isolation -------------------------------------------

def test_another_users_document_is_never_cited(client, det_user):
    r = client.post(
        "/api/v1/auth/register",
        json={"email": "iso-deterministic@example.com", "password": "Password123", "display_name": "ISO"},
    )
    if r.status_code == 409:
        r = client.post("/api/v1/auth/login",
                        json={"email": "iso-deterministic@example.com", "password": "Password123"})
    other = {"Authorization": f"Bearer {r.json()['access_token']}"}
    other_id, _ = indexed_doc(
        client, other, b"Secret of Isolated Corp. The budget is 99 barrels.\n", "secret.md")

    indexed_doc(client, det_user["headers"], AURORA.encode(), "aurora-report.md")
    res = _answer(det_user["email"], "What is the total budget for Project Aurora?")
    assert other_id not in [c["document_id"] for c in res.citations]
    assert "99 barrels" not in res.answer


def test_citations_only_reference_the_requested_document(client, det_user):
    a_id, _ = indexed_doc(client, det_user["headers"], AURORA.encode(), "aurora-report.md")
    b_id, _ = indexed_doc(client, det_user["headers"], BETA.encode(), "beta-report.md")
    res = _answer(det_user["email"], "What is the total budget for Project Aurora?", document_ids=[a_id])
    assert b_id not in [c["document_id"] for c in res.citations]
    assert res.citations and all(c["document_id"] == a_id for c in res.citations)


# --- 13. response mode metadata and valid citations -----------------------------

def test_deterministic_mode_is_reported_and_citations_are_valid(client, det_user):
    doc_id, _ = indexed_doc(client, det_user["headers"], AURORA.encode(), "aurora-report.md")
    r = client.post(
        "/api/v1/chat",
        json={"question": "What is the total budget for Project Aurora?",
              "document_ids": [doc_id], "model": "deterministic"},
        headers=det_user["headers"],
    )
    assert r.status_code == 200
    body = r.json()
    assert body["evidence_sufficient"] is True
    meta = body["retrieval_meta"]
    assert meta["generation_mode"] == "deterministic"
    assert body["citations"]
    for c in body["citations"]:
        assert c["document_id"] == doc_id
        assert c["chunk_id"]
        assert c["document_name"] == "aurora-report.md"
    assert "417,250" in body["content"]


def test_refusal_keeps_its_mode_and_cites_nothing(client, det_user):
    doc_id, _ = indexed_doc(client, det_user["headers"], AURORA.encode(), "aurora-report.md")
    r = client.post(
        "/api/v1/chat",
        json={"question": "What was the shrimp count on the space station?",
              "document_ids": [doc_id], "model": "deterministic"},
        headers=det_user["headers"],
    )
    body = r.json()
    assert body["evidence_sufficient"] is False
    assert body["citations"] == []
    assert body["retrieval_meta"]["generation_mode"] == "deterministic"


# --- 12. fallback after an OpenCode failure -------------------------------------

class _FakeClient:
    """Fake OpenCode client; every call fails with a configured error."""

    error: Exception = oc.OpenCodeError("OpenCode server error (HTTP 500)")

    def __init__(self, base_url, timeout=30):
        pass

    def list_models(self, fresh=False, cache_seconds=30):
        return [oc.ModelInfo(id="beam-free", provider_id="opencode", name="Beam", pricing="free")]

    def generate(self, provider_id, model_id, system, user, agent="build"):
        raise type(self).error

    def close(self):
        pass


PASSAGES = [
    Passage(chunk_id="c1", document_id="d1", document_name="fees.txt",
            text="The fee is GBP 5 per month.", page_number=1, section="fees",
            similarity=0.9, src_index=1),
]


@pytest.mark.parametrize("error", [
    oc.OpenCodeError("OpenCode authorization error (HTTP 403)"),
    oc.OpenCodeError("OpenCode is not reachable"),           # timeout / connection error
    oc.OpenCodeError("OpenCode returned a malformed response"),
])
def test_opencode_failures_fall_back_to_deterministic(monkeypatch, error):
    s = get_settings()
    monkeypatch.setattr(s, "llm_provider", "opencode")
    monkeypatch.setattr(s, "opencode_default_model", "")
    monkeypatch.setattr(s, "opencode_allowed_models", [])
    monkeypatch.setattr(oc, "OpenCodeClient", _FakeClient)
    _FakeClient.error = error

    raw, res = generate_grounded(PASSAGES, "What is the fee?", None, model_pref="beam-free")
    assert res.generation_mode == "fallback"
    assert res.generation_notice
    assert "GBP 5" in raw
    # A fallback answer keeps the citations that make it checkable and never
    # invents a confidence score for itself.
    citations, sufficient, clean = validate_citations(raw, PASSAGES)
    assert citations and sufficient
    assert "confidence" not in clean.lower()


def test_opencode_answer_with_invalid_citation_falls_back(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "llm_provider", "opencode")
    monkeypatch.setattr(s, "opencode_default_model", "")
    monkeypatch.setattr(s, "opencode_allowed_models", [])

    class Citing(_FakeClient):
        def generate(self, provider_id, model_id, system, user, agent="build"):
            return oc.GenerationResult(text="The fee is GBP 5. [src:42]",
                                       model_id=model_id, provider_id=provider_id)

    monkeypatch.setattr(oc, "OpenCodeClient", Citing)
    raw, res = generate_grounded(PASSAGES, "What is the fee?", None, model_pref="beam-free")
    assert res.generation_mode == "fallback"
    assert "[src:42]" not in raw
    assert "GBP 5" in raw
