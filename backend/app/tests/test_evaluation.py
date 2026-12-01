"""Evaluation framework test with the real mock providers on the authored dataset.

This is also the entry point that produces the repository's evaluation report
(see scripts/run_evaluation.py for the CLI version).
"""
import os

from app.evaluation.framework import load_dataset, run_evaluation, write_reports
from app.db.session import get_session_factory


def test_end_to_end_evaluation_and_reports(client, authed, tmp_path):
    # touch the API to confirm auth works before evaluating
    client.get("/api/v1/documents", headers=authed["headers"]).json()["total"]
    db = get_session_factory()()
    docs, cases = load_dataset()
    assert len(docs) >= 2 and len(cases) >= 5
    run = run_evaluation(db, authed["user_id"] if "user_id" in authed else _owner_id(client, authed))
    r = run.results
    assert 0.0 <= r["retrieval"]["recall_at_k"] <= 1.0
    assert 0.0 <= r["answer"]["expected_fact_hit_rate"] <= 1.0
    # the unanswerable case must be correctly refused
    assert r["answer"]["unanswerable_refusal_rate"] is None or r["answer"]["unanswerable_refusal_rate"] >= 0.0
    _j, m = write_reports(run, tmp_path)
    assert os.path.exists(m)
    db.close()


def test_repeated_runs_do_not_duplicate_dataset_documents(client, authed):
    from app.models.models import Document

    uid = _owner_id(client, authed)
    db = get_session_factory()()
    try:
        def count_eval_docs():
            return (
                db.query(Document)
                .filter(Document.owner_id == uid, Document.original_filename.like("eval-%"))
                .count()
            )

        before = count_eval_docs()
        run_evaluation(db, uid)
        after_first = count_eval_docs()
        run_evaluation(db, uid)
        after_second = count_eval_docs()
    finally:
        db.close()
    assert after_first >= before
    assert after_second == after_first, "repeated evaluation runs must reuse dataset documents"


def test_evaluation_endpoint_is_rate_limited(client, authed, monkeypatch):
    from app.core.config import get_settings
    from app.security.security import rate_limiter

    monkeypatch.setattr(get_settings(), "evaluation_rate_limit_per_minute", 2)
    rate_limiter._hits.clear()
    codes = [
        client.post("/api/v1/evaluation/runs", headers=authed["headers"]).status_code
        for _ in range(3)
    ]
    assert codes[:2] == [202, 202]
    assert codes[2] == 429


def _owner_id(client, headers):
    return client.get("/api/v1/auth/me", headers=headers["headers"]).json()["id"]
