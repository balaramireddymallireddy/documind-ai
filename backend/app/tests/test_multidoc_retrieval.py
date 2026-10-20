"""Regression tests: retrieval must rank by relevance across documents of any age.

Reproduces the reported failure: after newer documents are uploaded, questions
whose answers live in OLDER documents must still retrieve and cite the older
document. Retrieval evidence is asserted separately from answer wording, so a
failure clearly indicates whether retrieval or generation broke.
"""
from app.rag.retrieval import retrieve
from app.rag.pipeline import answer_question

from .conftest import indexed_doc

NEWER_NOISE = (
    "Meeting notes October 2026. " * 3
    + "The canteen will switch to oat milk starting Monday. "
    + "Remember to water the office fern twice a week. "
    + "The projector in room 4B is being replaced next Friday. "
    + "Team squash ladder scores: Priya 14, Tom 9, Ada 12. "
    + "Parking permits for level P2 must be renewed before the 30th. "
) * 6

AURORA = (
    "# Project Aurora — quarterly status report\n"
    "Financials. The total budget approved for Project Aurora is £417,250.\n"
    "Staffing. Two engineers joined in September; one contractor continues.\n"
    "Risks. The telemetry vendor migration may slip one sprint.\n"
)

QUESTION = "What is the total budget for Project Aurora?"
FACT = "417,250"


def _answer(client, email: str, question: str = QUESTION, document_ids=None):
    from app.db.session import get_session_factory
    from app.models.models import User

    db = get_session_factory()()
    try:
        uid = db.query(User).filter(User.email == email).first().id
        return answer_question(db, uid, question, document_ids=document_ids)
    finally:
        db.close()


def _retrieve(client, email: str, question: str = QUESTION, document_ids=None):
    from app.db.session import get_session_factory
    from app.models.models import User

    db = get_session_factory()()
    try:
        uid = db.query(User).filter(User.email == email).first().id
        return retrieve(db, uid, question, document_ids=document_ids)
    finally:
        db.close()


# --- Test 1: older document remains retrievable after a newer upload ------------

def test_old_document_wins_relevance_over_newer_irrelevant(client, authed):
    old_id, _ = indexed_doc(client, authed["headers"], AURORA.encode(), "aurora-report.md")
    newer = "# Office bulletin\n" + NEWER_NOISE + "Reminder: the reimbursement window closes soon."
    new_id, _ = indexed_doc(client, authed["headers"], newer.encode(), "bulletin.md")

    cands = _retrieve(client, authed["email"])
    assert cands, "no candidates retrieved"
    top = cands[0]
    assert top["document_id"] == old_id, (
        f"newer irrelevant document outranked older relevant document: {cands}"
    )


def test_answer_cites_old_document(client, authed):
    indexed_doc(client, authed["headers"], AURORA.encode(), "aurora-report.md")
    newer = "# Office bulletin\n" + NEWER_NOISE + "Reminder: the reimbursement window closes soon."
    indexed_doc(client, authed["headers"], newer.encode(), "bulletin.md")

    res = _answer(client, authed["email"])
    assert res.evidence_sufficient, res.answer
    assert res.citations, "no citations produced"
    assert all(c["document_name"] == "aurora-report.md" for c in res.citations), res.citations
    assert any(FACT in c["excerpt"] for c in res.citations), res.citations
    assert FACT in res.answer


# --- Test 2: three documents stay searchable after each other's uploads ---------

def test_three_documents_remain_searchable(client, authed):
    specs = {
        "one.md": ("Alpha", "Alpha memo. The tariff for Alpha shipping is 112 pounds per ton."),
        "two.md": ("Beta", "Beta memo. The tariff for Beta shipping is 265 pounds per ton."),
        "three.md": ("Gamma", "Gamma memo. The tariff for Gamma shipping is 980 pounds per ton."),
    }
    ids = {}
    for name, (_term, text) in specs.items():
        doc_id, _ = indexed_doc(client, authed["headers"], text.encode(), name)
        ids[name] = doc_id
        # After every upload, ask about every previously indexed fact.
        for q_name, (term, _) in specs.items():
            if q_name not in ids:
                continue
            q = f"What is the tariff for {term} shipping?"
            res = _answer(client, authed["email"], question=q)
            assert res.evidence_sufficient, (q, res.answer)
            assert ids[q_name] in [c["document_id"] for c in res.citations], (q, res.answer)


# --- Test 3: explicit document selection stays scoped ---------------------------

def test_explicit_document_selection_restricts_retrieval(client, authed):
    old_id, _ = indexed_doc(client, authed["headers"], AURORA.encode(), "aurora-report.md")
    newer = "# Office bulletin\n" + NEWER_NOISE + "Reminder: the reimbursement window closes soon."
    new_id, _ = indexed_doc(client, authed["headers"], newer.encode(), "bulletin.md")

    cands = _retrieve(client, authed["email"], document_ids=[new_id])
    assert cands and all(c["document_id"] == new_id for c in cands)
    cands = _retrieve(client, authed["email"], document_ids=[old_id])
    assert cands and all(c["document_id"] == old_id for c in cands)


# --- Test 4: relevant source beats irrelevant recency (near-duplicate titles) ----

def test_relevant_source_beats_recency_tie(client, authed):
    # Same document name family: an old doc with the fact, then a NEWER doc
    # with the same title but no fact.
    old_id, _ = indexed_doc(client, authed["headers"], AURORA.encode(), "aurora-report.md")
    newer = ("# Project Aurora — quarterly status report (v2)\n"
             "Formatting notes only. No financial figures in this revision.\n" + NEWER_NOISE)
    indexed_doc(client, authed["headers"], newer.encode(), "aurora-report-v2.md")

    res = _answer(client, authed["email"])
    assert res.evidence_sufficient
    assert any(FACT in c["excerpt"] for c in res.citations), res.citations
    assert FACT in res.answer


# --- Test 5: cross-user isolation in retrieval -----------------------------------

def test_retrieval_never_leaks_other_users_documents(client, authed):
    client.post(
        "/api/v1/auth/register",
        json={"email": "iso-rag@example.com", "password": "Password123", "display_name": "ISO"},
    )
    r = client.post("/api/v1/auth/login", json={"email": "iso-rag@example.com", "password": "Password123"})
    other_h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    indexed_doc(client, other_h, "Secret of Isolated Corp: budget is 99 barrels.".encode(), "secret.md")

    cands = _retrieve(client, authed["email"], "budget")
    assert all(c["document_id"] != "" for c in cands)
    from app.db.session import get_session_factory
    from app.models.models import Document, User

    db = get_session_factory()()
    try:
        me = db.query(User).filter(User.email == authed["email"]).first().id
        visible_ids = {d.id for d in db.query(Document.id).filter(Document.owner_id == me).all()}
    finally:
        db.close()
    assert all(c["document_id"] in visible_ids for c in cands)


# --- Test 6: delete one document, others remain fully retrievable ----------------

def test_delete_does_not_corrupt_other_documents(client, authed):
    old_id, _ = indexed_doc(client, authed["headers"], AURORA.encode(), "aurora-report.md")
    other = "Delta memo. The tariff for Delta shipping is 77 pounds per ton."
    other_id, _ = indexed_doc(client, authed["headers"], other.encode(), "delta.md")

    r = client.delete(f"/api/v1/documents/{old_id}", headers=authed["headers"])
    assert r.status_code == 204

    cands = _retrieve(client, authed["email"], "What is the tariff for Delta shipping?")
    assert all(c["document_id"] != old_id for c in cands), cands
    res = _answer(client, authed["email"], "What is the tariff for Delta shipping?")
    assert res.evidence_sufficient, res.answer
    assert other_id in [c["document_id"] for c in res.citations], (res.answer, res.citations)


# --- Test 7: re-upload does not duplicate chunks ---------------------------------

def test_reupload_replaces_chunks(client, authed):
    doc_id, _ = indexed_doc(client, authed["headers"], AURORA.encode(), "aurora-report.md")
    from app.db.session import get_session_factory
    from app.models.models import DocumentChunk, User

    db = get_session_factory()()
    try:
        me = db.query(User).filter(User.email == authed["email"]).first().id
        before = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id, DocumentChunk.owner_id == me).count()
    finally:
        db.close()
    r = client.post(f"/api/v1/documents/{doc_id}/reprocess", headers=authed["headers"])
    assert r.status_code == 200
    from .conftest import wait_indexed
    wait_indexed(client, authed["headers"], doc_id)
    db = get_session_factory()()
    try:
        me = db.query(User).filter(User.email == authed["email"]).first().id
        after = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id, DocumentChunk.owner_id == me).count()
    finally:
        db.close()
    assert before == after, "re-upload must replace, not duplicate, chunks"


# --- Test 8: missing evidence stays honest ---------------------------------------

def test_missing_evidence_refuses_instead_of_citing_recent_upload(client, authed):
    indexed_doc(client, authed["headers"], AURORA.encode(), "aurora-report.md")
    newer = "# Office bulletin\n" + NEWER_NOISE
    indexed_doc(client, authed["headers"], newer.encode(), "bulletin.md")

    res = _answer(client, authed["email"], "What was the shrimp count on the space station?")
    assert not res.evidence_sufficient, res.answer
    assert res.citations == [], "must not cite unrelated recent uploads"
