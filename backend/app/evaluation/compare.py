"""Compare two stress-evaluation reports produced on the identical dataset.

Pure functions over the JSON reports, so the analysis is reproducible and
testable: the baseline and candidate must both come from
``scripts/run_rag_stress.py`` over ``stress-v1`` (labels are never adjusted).

The candidate may legitimately differ only in embedding provider/model. Case ids
are the join key; a case present in one report but not the other is reported as
a structural error rather than silently skipped.
"""
from __future__ import annotations


def _get(report: dict, *path, default=None):
    node = report
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _case_recall(case: dict) -> float:
    labelled = case.get("relevant_chunks_labelled") or 0
    if not labelled:
        return 0.0
    return (case.get("relevant_chunks_found") or 0) / labelled


def _retrieval_ms_avg(report: dict):
    values = [c.get("retrieval_ms") for c in report.get("cases", []) if c.get("retrieval_ms") is not None]
    return round(sum(values) / len(values), 2) if values else None


_METRICS = [
    ("chunk_recall_at_1", ("retrieval", "chunk_recall_by_k", "1")),
    ("chunk_recall_at_3", ("retrieval", "chunk_recall_by_k", "3")),
    ("chunk_recall_at_k", ("retrieval", "chunk_recall_by_k", "6")),
    ("document_recall_at_1", ("retrieval", "document_recall_by_k", "1")),
    ("document_recall_at_3", ("retrieval", "document_recall_by_k", "3")),
    ("document_recall_at_k", ("retrieval", "document_recall_by_k", "6")),
    ("mrr", ("retrieval", "mrr")),
    ("top1_relevant_source_rate", ("retrieval", "top1_relevant_source_rate")),
    ("expected_fact_hit_rate", ("answer", "expected_fact_hit_rate")),
    ("citation_precision_vs_labels", ("answer", "citation_precision_vs_labels")),
    ("unsupported_answer_rate", ("answer", "unsupported_answer_rate")),
    ("false_refusal_rate", ("answer", "false_refusal_rate")),
    ("behaviour_pass_rate", ("behaviour", "pass_rate")),
]


def _behaviour_pass_rate(report: dict) -> float | None:
    cases = report.get("cases") or []
    if not cases:
        return None
    passed = sum(1 for c in cases if c.get("behaviour_ok"))
    return round(passed / len(cases), 4)


def compare_reports(baseline: dict, candidate: dict) -> dict:
    """Metric deltas plus case-level improvements and regressions.

    ``candidate - baseline`` is the sign convention for every delta: positive is
    better for recall/MRR/fact/citation/precision metrics, negative is better
    for unsupported/false-refusal/latency metrics.
    """
    base_cases = {c["id"]: c for c in baseline.get("cases", [])}
    cand_cases = {c["id"]: c for c in candidate.get("cases", [])}
    if set(base_cases) != set(cand_cases):
        missing = sorted(set(base_cases) - set(cand_cases))
        extra = sorted(set(cand_cases) - set(base_cases))
        raise ValueError(f"reports cover different cases (missing={missing}, extra={extra})")

    metrics = []
    for name, path in _METRICS:
        if name == "behaviour_pass_rate":
            b, c = _behaviour_pass_rate(baseline), _behaviour_pass_rate(candidate)
        else:
            b, c = _get(baseline, *path), _get(candidate, *path)
        delta = round(c - b, 4) if isinstance(b, (int, float)) and isinstance(c, (int, float)) else None
        metrics.append({"name": name, "baseline": b, "candidate": c, "delta": delta})
    b_lat, c_lat = _retrieval_ms_avg(baseline), _retrieval_ms_avg(candidate)
    metrics.append({
        "name": "retrieval_latency_ms_avg",
        "baseline": b_lat,
        "candidate": c_lat,
        "delta": round(c_lat - b_lat, 2) if b_lat is not None and c_lat is not None else None,
    })

    cases = []
    improved = regressed = unchanged = 0
    for case_id, base in base_cases.items():
        cand = cand_cases[case_id]
        b_recall, c_recall = _case_recall(base), _case_recall(cand)
        b_mrr, c_mrr = base.get("case_mrr", 0.0), cand.get("case_mrr", 0.0)
        recall_delta = round(c_recall - b_recall, 4)
        mrr_delta = round(c_mrr - b_mrr, 4)
        direction = 0
        if recall_delta > 0 or (recall_delta == 0 and mrr_delta > 0):
            direction, improved = 1, improved + 1
        elif recall_delta < 0 or mrr_delta < 0:
            direction, regressed = -1, regressed + 1
        else:
            unchanged += 1
        cases.append({
            "id": case_id,
            "category": base.get("category"),
            "question": base.get("question"),
            "baseline_ranks": base.get("relevant_chunk_ranks") or [],
            "candidate_ranks": cand.get("relevant_chunk_ranks") or [],
            "baseline_chunk_recall": round(b_recall, 4),
            "candidate_chunk_recall": round(c_recall, 4),
            "recall_delta": recall_delta,
            "mrr_delta": mrr_delta,
            "baseline_sufficient": base.get("evidence_sufficient"),
            "candidate_sufficient": cand.get("evidence_sufficient"),
            "baseline_citations": base.get("citations"),
            "candidate_citations": cand.get("citations"),
            "baseline_retrieval_ms": base.get("retrieval_ms"),
            "candidate_retrieval_ms": cand.get("retrieval_ms"),
            "answer_changed": (base.get("answer") or "") != (cand.get("answer") or ""),
            "direction": direction,
        })

    return {
        "baseline": {
            "signature": _get(baseline, "measured_on", "embedding_signature"),
            "provider": _get(baseline, "measured_on", "embedding_provider"),
            "retrieval_mode": _get(baseline, "measured_on", "retrieval_mode"),
            "documents": _get(baseline, "corpus", "documents") or baseline.get("documents"),
            "distractors": _get(baseline, "corpus", "distractors"),
        },
        "candidate": {
            "signature": _get(candidate, "measured_on", "embedding_signature"),
            "provider": _get(candidate, "measured_on", "embedding_provider"),
            "retrieval_mode": _get(candidate, "measured_on", "retrieval_mode"),
            "documents": _get(candidate, "corpus", "documents") or candidate.get("documents"),
            "distractors": _get(candidate, "corpus", "distractors"),
        },
        "metrics": metrics,
        "cases": cases,
        "summary": {
            "improved": improved,
            "regressed": regressed,
            "unchanged": unchanged,
            "cases_total": len(cases),
        },
    }


def render_markdown(result: dict) -> str:
    """Human-readable report: metric deltas, then every changed case."""
    b, c = result["baseline"], result["candidate"]
    lines = [
        "# Embedding comparison",
        "",
        f"- Baseline: `{b['signature']}` · mode `{b['retrieval_mode']}` · "
        f"{b['documents']} documents (distractors: {b['distractors']})",
        f"- Candidate: `{c['signature']}` · mode `{c['retrieval_mode']}` · "
        f"{c['documents']} documents (distractors: {c['distractors']})",
        "",
        "| Metric | Baseline | Candidate | Δ (cand − base) |",
        "|---|---|---|---|",
    ]
    for m in result["metrics"]:
        delta = "—" if m["delta"] is None else f"{m['delta']:+.4f}"
        lines.append(f"| {m['name']} | {m['baseline']} | {m['candidate']} | {delta} |")
    s = result["summary"]
    lines += [
        "",
        f"Case-level: {s['improved']} improved, {s['regressed']} regressed, "
        f"{s['unchanged']} unchanged of {s['cases_total']} labelled cases.",
        "",
        "Positive Δ is better for recall/MRR/fact/citation metrics; negative Δ is "
        "better for unsupported-answer, false-refusal and latency metrics.",
        "",
    ]
    changed = [x for x in result["cases"] if x["direction"] != 0]
    if changed:
        lines += ["## Changed cases", ""]
        for x in changed:
            tag = "improved" if x["direction"] > 0 else "regressed"
            lines.append(
                f"- **{x['id']}** ({x['category']}, {tag}): ranks "
                f"{x['baseline_ranks']} → {x['candidate_ranks']}, "
                f"chunk recall {x['baseline_chunk_recall']} → {x['candidate_chunk_recall']}, "
                f"MRR Δ {x['mrr_delta']:+.4f}, sufficiency "
                f"{x['baseline_sufficient']} → {x['candidate_sufficient']}, "
                f"retrieval {x['baseline_retrieval_ms']} → {x['candidate_retrieval_ms']} ms"
            )
            lines.append(f"  - Q: {x['question']}")
    return "\n".join(lines) + "\n"
