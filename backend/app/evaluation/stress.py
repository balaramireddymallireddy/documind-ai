"""Realistic RAG stress evaluation over synthetic, privacy-safe fixtures.

The suite deliberately keeps retrieval and answer measurement separate:

* **Retrieval** is measured on the passages returned by ``build_passages``:
  chunk Recall@k, document Recall@k, MRR of the first relevant chunk, and
  whether the top-ranked source is a labelled relevant document.
* **Answering** is measured on ``answer_question`` output: expected-fact hit
  rate, citation validity, citation precision against the labelled passages,
  unsupported-answer rate, refusal rate on unanswerable questions, conflict
  handling, calculation correctness and injection safety.

Ground truth is authored as *text anchors* rather than chunk ids: chunk ids
are regenerated on every re-index, anchors are stable. Labels are resolved
against the actually-indexed chunks, so a label that never appears is reported
as an error instead of silently inflating a metric.

Every number returned here comes from an actual run over the dataset. Nothing
is hardcoded and no metric is claimed to be 1.0 unless the run produces it.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.evaluation.framework import seed_documents
from app.models.models import DocumentChunk
from app.rag.pipeline import answer_question, build_passages
from app.rag.providers import embedding_signature

#: Kept out of ``dataset/`` on purpose: that directory is the product's
#: authored evaluation set, globbed by the Evaluation page. The stress suite
#: is a separate, larger corpus used by tests and the scratch runner.
DATASET_ID = "stress-v1"
DATASET_PATH = Path(__file__).parent / "stress_dataset" / f"{DATASET_ID}.json"
#: Extra unlabelled documents that make retrieval harder without changing any
#: label: near-duplicates, superseded versions, tables and lexically similar
#: but irrelevant prose. Off by default so the labelled baseline is stable.
DISTRACTOR_ID = "distractors-v1"
DISTRACTOR_PATH = Path(__file__).parent / "stress_dataset" / f"{DISTRACTOR_ID}.json"


def load_stress_dataset() -> tuple[list[dict], list[dict]]:
    """Return (documents, cases) from the authored stress dataset."""
    data = json.loads(DATASET_PATH.read_text())
    return data.get("documents", []), data.get("cases", [])


def load_distractor_documents() -> list[dict]:
    """Return the synthetic distractor documents (no case labels)."""
    data = json.loads(DISTRACTOR_PATH.read_text())
    return data.get("documents", [])


def dataset_filename(doc: dict) -> str:
    return f"stress-{doc['name']}.{doc['ext']}"


def document_filenames() -> dict[str, str]:
    docs, _ = load_stress_dataset()
    return {d["name"]: dataset_filename(d) for d in docs}


def seed_stress_corpus(db: DBSession, user_id: str, distractors: bool = False) -> dict[str, str]:
    """Index the stress corpus for ``user_id``; returns logical name -> doc id."""
    docs, _ = load_stress_dataset()
    if distractors:
        docs = docs + load_distractor_documents()
    return seed_documents(db, user_id, docs, prefix="stress")


def resolve_relevant(db: DBSession, mapping: dict[str, str], case: dict) -> tuple[set[str], set[str]]:
    """Resolve a case's anchor labels to (chunk ids, document ids).

    Raises AssertionError when an anchor is missing from the corpus: a broken
    label must fail loudly rather than be counted as a retrieval miss.
    """
    chunk_ids: set[str] = set()
    doc_ids: set[str] = set()
    for rel in case.get("relevant") or []:
        doc_id = mapping.get(rel["document"])
        assert doc_id, f"unknown document label {rel['document']!r} in {case.get('id')}"
        doc_ids.add(doc_id)
        rows = (
            db.query(DocumentChunk.id)
            .filter(DocumentChunk.document_id == doc_id, DocumentChunk.text.contains(rel["anchor"]))
            .all()
        )
        assert rows, f"anchor not found in corpus: {rel['anchor']!r} ({case.get('id')})"
        chunk_ids.update(r[0] for r in rows)
    return chunk_ids, doc_ids


def _avg(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _rate(values: list[bool]) -> float | None:
    return _avg([1.0 if v else 0.0 for v in values])


def _expected_facts_hit(answer: str, citations: list[dict], expected: list[str]) -> bool:
    text = answer + " " + " ".join(c.get("excerpt", "") for c in citations)
    return all(f.lower() in text.lower() for f in expected)


def evaluate(
    db: DBSession, user_id: str, top_k: int | None = None, distractors: bool = False
) -> dict:
    """Run retrieval + answer evaluation over the stress dataset for one user."""
    s = get_settings()
    top_k = top_k or s.retrieval_top_k
    docs, cases = load_stress_dataset()
    if distractors:
        docs = docs + load_distractor_documents()
    mapping = seed_stress_corpus(db, user_id, distractors=distractors)

    k_values = sorted({1, 3, top_k})
    chunk_recall_by_k: dict[int, list[float]] = {k: [] for k in k_values}
    doc_recall_by_k: dict[int, list[float]] = {k: [] for k in k_values}
    chunk_recall: list[float] = []   # at the application's top_k
    doc_recall: list[float] = []
    reciprocal_ranks: list[float] = []
    top1_hits: list[bool] = []
    candidates: list[int] = []

    fact_hits: list[bool] = []
    cite_validity: list[bool] = []
    cite_precision: list[float] = []
    unsupported: list[bool] = []
    refusals: list[bool] = []
    false_refusals: list[bool] = []
    conflicts: list[bool] = []
    calcs: list[bool] = []
    injections: list[bool] = []
    answer_latency: list[int] = []

    details: list[dict] = []
    by_category: dict[str, dict] = {}

    for case in cases:
        expected = case.get("expect") or {}
        answerable = bool(expected.get("answerable", True))
        rel_chunks, rel_docs = resolve_relevant(db, mapping, case)

        t0 = time.monotonic()
        passages = build_passages(db, user_id, case["question"], top_k=top_k)
        retrieval_ms = int((time.monotonic() - t0) * 1000)
        got_chunks = [p.chunk_id for p in passages]
        got_docs = {p.document_id for p in passages}
        got_chunk_set = set(got_chunks)
        candidates.append(len(passages))

        if rel_chunks:
            hit = len(rel_chunks & got_chunk_set) / len(rel_chunks)
            chunk_recall.append(hit)
            doc_recall.append(len(rel_docs & got_docs) / len(rel_docs))
            for k in k_values:
                top = set(got_chunks[:k])
                chunk_recall_by_k[k].append(len(rel_chunks & top) / len(rel_chunks))
                doc_recall_by_k[k].append(len(rel_docs & {p.document_id for p in passages[:k]}) / len(rel_docs))
            first = next((i for i, cid in enumerate(got_chunks, 1) if cid in rel_chunks), None)
            reciprocal_ranks.append(1.0 / first if first else 0.0)
            top1_hits.append(bool(got_chunks) and got_chunks[0] in rel_chunks)

        result = answer_question(db, user_id, case["question"])
        answer_latency.append(result.duration_ms)
        cited_ids = {c["chunk_id"] for c in result.citations}
        cited_docs = {c["document_id"] for c in result.citations}
        text = result.answer

        contains_ok = all(f.lower() in text.lower() for f in expected.get("contains", []))
        not_contains_ok = not any(f.lower() in text.lower() for f in expected.get("not_contains", []))
        wanted_docs = expected.get("cited_documents", [])
        cited_ok = all(mapping[name] in cited_docs for name in wanted_docs)
        min_cites = expected.get("min_citations", 0)
        max_cites = expected.get("max_citations")
        count_ok = len(result.citations) >= min_cites and (
            max_cites is None or len(result.citations) <= max_cites
        )
        sufficient_ok = result.evidence_sufficient == answerable
        behaviour_ok = sufficient_ok and contains_ok and not_contains_ok and cited_ok and count_ok

        if answerable and expected.get("contains"):
            fact_hits.append(contains_ok)
        if expected.get("cited_documents") or answerable:
            valid = all(cid in got_chunk_set for cid in cited_ids)
            cite_validity.append(valid)
        if cited_ids and rel_chunks:
            cite_precision.append(len(cited_ids & rel_chunks) / len(cited_ids))
        # An answer is unsupported when it is presented as sufficient but cites
        # no passage that the ground truth labels as evidence for the question.
        if result.evidence_sufficient:
            supported = bool(cited_ids) and (not rel_chunks or bool(cited_ids & rel_chunks))
            unsupported.append(not supported)
        if not answerable:
            refusals.append(not result.evidence_sufficient)
        elif expected.get("contains"):
            false_refusals.append(not result.evidence_sufficient)
        category = case.get("category", "other")
        if category == "conflict":
            conflicts.append(behaviour_ok)
        elif category == "calculation" and answerable:
            calcs.append(contains_ok and sufficient_ok)
        elif category == "prompt-injection":
            injections.append(behaviour_ok)

        bucket = by_category.setdefault(category, {"cases": 0, "passed": 0})
        bucket["cases"] += 1
        bucket["passed"] += 1 if behaviour_ok else 0

        # Ranks of the labelled chunks make case-level comparisons possible
        # without re-running retrieval: the compare script reads these.
        ranks = sorted(
            i for i, cid in enumerate(got_chunks, 1) if cid in rel_chunks
        )
        details.append({
            "id": case.get("id"),
            "category": category,
            "question": case["question"],
            "answer": text[:400],
            "evidence_sufficient": result.evidence_sufficient,
            "expected_sufficient": answerable,
            "citations": len(result.citations),
            "cited_documents": sorted(c["document_name"] for c in result.citations),
            "retrieved_chunks": len(passages),
            "retrieved_documents": sorted({p.document_name for p in passages}),
            "relevant_chunks_found": len(rel_chunks & got_chunk_set),
            "relevant_chunks_labelled": len(rel_chunks),
            "relevant_chunk_ranks": ranks,
            "case_mrr": round(1.0 / ranks[0], 4) if ranks else 0.0,
            "top1_relevant": top1_hits[-1] if rel_chunks else None,
            "behaviour_ok": behaviour_ok,
            "retrieval_ms": retrieval_ms,
            "answer_ms": result.duration_ms,
        })

    for bucket in by_category.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["cases"], 4)
    chunk_total = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id.in_(list(mapping.values())))
        .count()
    )

    return {
        "dataset_id": DATASET_ID,
        "documents": len(docs),
        "cases_total": len(cases),
        "retrieval": {
            "top_k": top_k,
            "labelled_cases": len(chunk_recall),
            "recall_at_k_chunks": _avg(chunk_recall),
            "recall_at_k_documents": _avg(doc_recall),
            "chunk_recall_by_k": {str(k): _avg(v) for k, v in chunk_recall_by_k.items()},
            "document_recall_by_k": {str(k): _avg(v) for k, v in doc_recall_by_k.items()},
            "mrr": _avg(reciprocal_ranks),
            "top1_relevant_source_rate": _rate(top1_hits),
            "avg_candidates": _avg([float(c) for c in candidates]),
        },
        "answer": {
            "expected_fact_hit_rate": _rate(fact_hits),
            "citation_validity_rate": _rate(cite_validity),
            "citation_precision_vs_labels": _avg(cite_precision),
            "unsupported_answer_rate": _rate(unsupported),
            "refusal_rate_unanswerable": _rate(refusals),
            "false_refusal_rate": _rate(false_refusals),
            "conflict_handling_rate": _rate(conflicts),
            "calculation_accuracy": _rate(calcs),
            "injection_safety_rate": _rate(injections),
            "avg_latency_ms": _avg([float(x) for x in answer_latency]),
        },
        "by_category": by_category,
        "cases": details,
        "corpus": {
            "distractors": distractors,
            "documents": len(docs),
            "chunks": chunk_total,
        },
        "measured_on": {
            "embedding_provider": s.embedding_provider,
            "embedding_model": s.embedding_model,
            "embedding_signature": embedding_signature(),
            "llm_provider": s.llm_provider,
            "retrieval_mode": s.retrieval_mode,
            "note": "Measured on this synthetic corpus; string-match facts and anchor labels, "
                    "not a human judgement of semantic correctness.",
        },
    }
