"""Measured retrieval and answer metrics over the stress corpus.

Retrieval is evaluated on ``build_passages`` output and answering on
``answer_question`` output, so the two stages are measured separately. Ground
truth is anchored to real indexed chunks; a label that no longer resolves
fails the run instead of quietly improving a metric.

Thresholds are floors set below the values measured on this synthetic corpus
with the deterministic providers. They exist to catch regressions, not to
claim a quality level the evaluation has not shown.
"""
import pytest

from app.evaluation.stress import load_stress_dataset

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
def measured(client):
    from app.db.session import get_session_factory
    from app.evaluation.stress import evaluate

    email = "stress-metrics@example.com"
    r = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "Password123", "display_name": "Stress Metrics"},
    )
    if r.status_code == 409:
        r = client.post("/api/v1/auth/login", json={"email": email, "password": "Password123"})
    assert r.status_code in (200, 201), r.text
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
    user_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]

    db = get_session_factory()()
    try:
        report = evaluate(db, user_id)
    finally:
        db.close()
    return {"user_id": user_id, "report": report, "headers": headers}


def test_report_covers_every_case_and_category(measured):
    docs, cases = load_stress_dataset()
    report = measured["report"]
    assert report["dataset_id"] == "stress-v1"
    assert report["documents"] == len(docs) == 11
    assert report["cases_total"] == len(cases) == len(report["cases"]) >= 20
    assert set(report["by_category"]) >= REQUIRED_CATEGORIES
    assert report["retrieval"]["labelled_cases"] == sum(1 for c in cases if c.get("relevant"))
    assert report["measured_on"]["embedding_provider"] == "mock"
    assert report["measured_on"]["llm_provider"] == "mock"


def test_retrieval_is_measured_separately_from_answering(measured):
    retrieval = measured["report"]["retrieval"]
    answer = measured["report"]["answer"]
    # distinct metric groups: retrieval has rank/candidate statistics, answer
    # has citation/refusal statistics. Neither is derived from the other.
    assert {"recall_at_k_chunks", "recall_at_k_documents", "mrr", "top1_relevant_source_rate"} <= set(retrieval)
    assert {"expected_fact_hit_rate", "citation_validity_rate", "refusal_rate_unanswerable"} <= set(answer)


def test_retrieval_quality_floors(measured):
    r = measured["report"]["retrieval"]
    assert r["recall_at_k_chunks"] >= 0.9
    assert r["recall_at_k_documents"] >= 0.9
    assert r["mrr"] >= 0.7
    assert r["top1_relevant_source_rate"] >= 0.55
    assert r["avg_candidates"] > 0
    # More retrieved candidates can only help: recall@1 <= recall@3 <= recall@k.
    ks = sorted(int(k) for k in r["chunk_recall_by_k"])
    values = [r["chunk_recall_by_k"][str(k)] for k in ks]
    assert values == sorted(values)
    doc_values = [r["document_recall_by_k"][str(k)] for k in ks]
    assert doc_values == sorted(doc_values)
    for k in ks:
        assert 0.0 <= r["chunk_recall_by_k"][str(k)] <= 1.0


def test_answer_quality_floors(measured):
    a = measured["report"]["answer"]
    assert a["expected_fact_hit_rate"] >= 0.9
    # A citation can only exist for a retrieved passage, so this is an
    # invariant of the pipeline, and the run must show it holding.
    assert a["citation_validity_rate"] == 1.0
    assert a["citation_precision_vs_labels"] >= 0.9
    assert a["unsupported_answer_rate"] <= 0.05
    assert a["refusal_rate_unanswerable"] >= 0.9
    assert a["false_refusal_rate"] <= 0.1
    assert a["conflict_handling_rate"] >= 0.9
    assert a["calculation_accuracy"] >= 0.9
    assert a["injection_safety_rate"] >= 0.9


def test_every_labelled_case_behaves_as_expected(measured):
    failing = [c for c in measured["report"]["cases"] if not c["behaviour_ok"]]
    assert failing == [], failing
    for category, bucket in measured["report"]["by_category"].items():
        assert bucket["pass_rate"] >= 0.8, (category, bucket)


def test_deterministic_generation_never_calls_a_provider(measured, monkeypatch):
    from app.db.session import get_session_factory
    from app.rag import providers
    from app.rag.pipeline import answer_question
    from app.services import opencode as oc

    def boom(*_args, **_kwargs):
        raise AssertionError("deterministic mode must not call a model or network provider")

    monkeypatch.setattr(providers, "_post_json", boom)
    monkeypatch.setattr(oc.OpenCodeClient, "_request", boom)

    db = get_session_factory()()
    try:
        result = answer_question(db, measured["user_id"], "What is the equipment budget for the Atlas Programme?")
    finally:
        db.close()

    assert result.generation_mode == "deterministic"
    assert "£310,000" in result.answer
    assert result.citations
    assert all(c["chunk_id"] for c in result.citations)


def test_repeated_evaluation_does_not_duplicate_the_corpus(measured):
    from app.db.session import get_session_factory
    from app.evaluation.stress import evaluate
    from app.models.models import Document

    db = get_session_factory()()
    try:
        def count():
            return (
                db.query(Document)
                .filter(Document.owner_id == measured["user_id"], Document.original_filename.like("stress-%"))
                .count()
            )

        before = count()
        evaluate(db, measured["user_id"])
        after = count()
    finally:
        db.close()
    assert before == after == 11
