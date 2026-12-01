"""Evaluation tooling tests: report comparison, distractors, provider failure."""
import pytest

from app.core.config import get_settings
from app.evaluation.compare import compare_reports, render_markdown
from app.evaluation.stress import (
    load_distractor_documents,
    load_stress_dataset,
)

from .conftest import wait_indexed


def _case(case_id, *, ranks, labelled=1, found=1, sufficient=True, retrieval_ms=1, answer="a"):
    return {
        "id": case_id,
        "category": "factual",
        "question": f"q-{case_id}",
        "answer": answer,
        "evidence_sufficient": sufficient,
        "expected_sufficient": True,
        "citations": 1,
        "relevant_chunks_labelled": labelled,
        "relevant_chunks_found": found,
        "relevant_chunk_ranks": ranks,
        "case_mrr": round(1.0 / ranks[0], 4) if ranks else 0.0,
        "behaviour_ok": True,
        "retrieval_ms": retrieval_ms,
    }


def _report(signature, *, recall1, mrr, cases):
    return {
        "cases_total": len(cases),
        "documents": 11,
        "retrieval": {
            "chunk_recall_by_k": {"1": recall1, "3": 1.0, "6": 1.0},
            "document_recall_by_k": {"1": recall1, "3": 1.0, "6": 1.0},
            "mrr": mrr,
            "top1_relevant_source_rate": recall1,
        },
        "answer": {
            "expected_fact_hit_rate": 1.0,
            "citation_precision_vs_labels": 1.0,
            "unsupported_answer_rate": 0.0,
            "false_refusal_rate": 0.0,
        },
        "corpus": {"distractors": False, "documents": 11, "chunks": 14},
        "cases": cases,
        "measured_on": {
            "embedding_provider": signature.split(":")[0],
            "embedding_signature": signature,
            "retrieval_mode": "hybrid",
        },
    }


def test_comparison_reports_metric_and_case_deltas():
    baseline = _report("mock:mock-embed-1:256", recall1=0.5, mrr=0.6, cases=[
        _case("a", ranks=[2]),
        _case("b", ranks=[1]),
        _case("c", ranks=[4], retrieval_ms=2),
    ])
    candidate = _report("sentence_transformers:m:384", recall1=0.75, mrr=0.8, cases=[
        _case("a", ranks=[1]),
        _case("b", ranks=[3]),
        _case("c", ranks=[4], retrieval_ms=6),
    ])
    result = compare_reports(baseline, candidate)
    metrics = {m["name"]: m for m in result["metrics"]}
    assert metrics["chunk_recall_at_1"]["delta"] == pytest.approx(0.25)
    assert metrics["mrr"]["delta"] == pytest.approx(0.2)
    # (1 + 1 + 6)/3 - (1 + 1 + 2)/3
    assert metrics["retrieval_latency_ms_avg"]["delta"] == pytest.approx(4 / 3, abs=0.01)
    assert result["summary"] == {"improved": 1, "regressed": 1, "unchanged": 1, "cases_total": 3}
    by_id = {c["id"]: c for c in result["cases"]}
    assert by_id["a"]["direction"] == 1
    assert by_id["b"]["direction"] == -1
    assert by_id["c"]["direction"] == 0


def test_comparison_refuses_reports_with_different_cases():
    baseline = _report("mock:m:256", recall1=1.0, mrr=1.0, cases=[_case("a", ranks=[1])])
    candidate = _report("other:m:384", recall1=1.0, mrr=1.0, cases=[_case("b", ranks=[1])])
    with pytest.raises(ValueError, match="different cases"):
        compare_reports(baseline, candidate)


def test_markdown_lists_changed_cases():
    baseline = _report("mock:m:256", recall1=0.5, mrr=0.5, cases=[_case("a", ranks=[2])])
    candidate = _report("real:m:384", recall1=1.0, mrr=1.0, cases=[_case("a", ranks=[1])])
    text = render_markdown(compare_reports(baseline, candidate))
    assert "sentence_transformers" not in text
    assert "**a**" in text and "improved" in text
    assert "chunk_recall_at_1" in text


def test_distractors_are_synthetic_and_do_not_change_labels():
    docs, cases = load_stress_dataset()
    distractors = load_distractor_documents()
    stress_names = {d["name"] for d in docs}
    distractor_names = {d["name"] for d in distractors}
    assert len(distractors) >= 10
    assert not (stress_names & distractor_names)
    labelled = {rel["document"] for case in cases for rel in case.get("relevant") or []}
    assert labelled <= stress_names
    assert not (labelled & distractor_names)


def test_provider_failure_is_visible_on_the_document(client, authed, monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "embedding_provider", "openai_compatible")
    monkeypatch.setattr(s, "embedding_base_url", "")
    monkeypatch.setattr(s, "embedding_api_key", "")
    files = {"file": ("provider.md", b"# Provider\n\nSome text.\n", "text/markdown")}
    r = client.post("/api/v1/documents", files=files, headers=authed["headers"])
    assert r.status_code == 201
    status = wait_indexed(client, authed["headers"], r.json()["id"])
    assert status["status"] == "failed"
    assert "not configured" in status["error"]
