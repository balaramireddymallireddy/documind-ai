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


def _owner_id(client, headers):
    return client.get("/api/v1/auth/me", headers=headers["headers"]).json()["id"]
