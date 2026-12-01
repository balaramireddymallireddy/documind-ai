"""Evaluation framework: dataset, metrics, runs, and CLI.

Metrics are computed from the real pipeline over a small authored dataset:
- Retrieval: Recall@k, MRR over labeled cases.
- Answer: expected-fact hit rate, unanswerable refusals, citation validity.
All numbers are produced by actual runs; nothing is hardcoded here.
"""
import json
import statistics
from pathlib import Path

from sqlalchemy.orm import Session as DBSession

from app.core.config import get_settings
from app.ingestion import parsers
from app.ingestion.pipeline import process_document_blocking
from app.models.models import Document, DocumentChunk, EvaluationRun
from app.rag.pipeline import answer_question, build_passages

DATASET_DIR = Path(__file__).parent / "dataset"


def load_dataset() -> tuple[list[dict], list[dict]]:
    """Returns (documents, cases) from the authored evaluation dataset."""
    docs, cases = [], []
    for f in sorted(DATASET_DIR.glob("*.json")):
        data = json.loads(f.read_text())
        docs.extend(data.get("documents", []))
        cases.extend(data.get("cases", []))
    return docs, cases


def seed_documents(db: DBSession, user_id: str, docs: list[dict], prefix: str = "eval") -> dict[str, str]:
    """Ensure ``docs`` exist and are indexed for ``user_id``. Returns name->doc_id.

    Reuses an already-indexed document with identical content, so repeated
    evaluation runs do not accumulate duplicate documents, chunks and files.
    """
    mapping = {}
    for d in docs:
        content = d["content"].encode()
        ext = d["ext"]
        digest = parsers.sha256(content)
        filename = f"{prefix}-{d['name']}.{ext}"
        existing = (
            db.query(Document)
            .filter(
                Document.owner_id == user_id,
                Document.original_filename == filename,
                Document.sha256 == digest,
            )
            .order_by(Document.created_at.desc())
            .first()
        )
        if existing and existing.status == "indexed":
            mapping[d["name"]] = existing.id
            continue
        if existing:
            process_document_blocking(existing.id)
            mapping[d["name"]] = existing.id
            continue
        from app.ingestion.pipeline import store_file
        stored, _rel = store_file(content, f"eval.{ext}", user_id)
        doc = Document(
            owner_id=user_id,
            original_filename=filename,
            stored_filename=stored,
            file_ext=ext,
            file_size=len(content),
            sha256=digest,
            status="uploaded",
        )
        db.add(doc)
        db.commit()
        mapping[d["name"]] = doc.id
        process_document_blocking(doc.id)
    return mapping


def seed_evaluation_documents(db: DBSession, user_id: str) -> dict[str, str]:
    """Index the authored evaluation dataset for ``user_id``."""
    docs, _ = load_dataset()
    return seed_documents(db, user_id, docs, prefix="eval")


def run_evaluation(db: DBSession, user_id: str, top_k: int | None = None) -> EvaluationRun:
    s = get_settings()
    _docs, cases = load_dataset()
    name_to_id = seed_evaluation_documents(db, user_id)

    doc_recall, chunk_recall, mrr = [], [], []
    fact_hits, refusals, cite_ok, lat = [], [], [], []
    total_chunks = 0
    details = []
    for case in cases:
        doc_ids = [name_to_id[d] for d in case["documents"] if d in name_to_id]
        t0 = _ms()
        passages = build_passages(db, user_id, case["question"], None, doc_ids, top_k=top_k)
        ret_ms = _ms() - t0
        got = {p.chunk_id for p in passages}
        got_docs = {p.document_id for p in passages}
        # Document-level recall@k: the dataset labels relevant documents. A
        # case may legitimately label none (a pure out-of-corpus question).
        relevant_docs = {name_to_id[d] for d in case["documents"] if d in name_to_id}
        if relevant_docs:
            doc_recall.append(sum(1 for d in relevant_docs if d in got_docs) / len(relevant_docs))
        # Chunk-level labels are text anchors (chunk ids are regenerated on
        # re-index, so an authored chunk id could never match) plus any
        # explicitly supplied ids for callers that do know them.
        relevant = set(case.get("relevant_chunk_ids") or [])
        for lab in case.get("relevant_chunks") or []:
            rows = (
                db.query(DocumentChunk.id)
                .filter(
                    DocumentChunk.document_id == name_to_id[lab["document"]],
                    DocumentChunk.text.contains(lab["anchor"]),
                )
                .all()
            )
            relevant |= {r[0] for r in rows}
        if relevant:
            chunk_recall.append(len(relevant & got) / len(relevant))
            rr = 0.0
            for rank, p in enumerate(passages, start=1):
                if p.chunk_id in relevant:
                    rr = 1.0 / rank
                    break
            mrr.append(rr)
        result = answer_question(db, user_id, case["question"], None, doc_ids)
        lat.append(result.duration_ms)
        if not case.get("answerable", True):
            refusals.append(1 if (not result.evidence_sufficient) else 0)
        else:
            norm = (result.answer + (" " + " ".join(c["excerpt"] for c in result.citations) if result.citations else "")).lower()
            found = sum(1 for f in case.get("expected_facts", []) if f.lower() in norm)
            exp = len(case.get("expected_facts", [])) or 1
            fact_hits.append(found / exp)
        cite_ok.append(
            1.0 if all(c["chunk_id"] in {p.chunk_id for p in passages} for c in result.citations) and (
                result.citations or not case.get("answerable", True)
            ) else 0.0
        )
        total_chunks += len(passages)
        details.append({"question": case["question"], "answer": result.answer[:200],
                        "evidence_sufficient": result.evidence_sufficient,
                        "retrieval_time_ms": ret_ms, "total_ms": result.duration_ms})

    run = EvaluationRun(
        owner_id=user_id,
        dataset_id="default-v1",
        embedder=s.embedding_provider,
        retriever_mode=s.retrieval_mode,
        cases_total=len(cases),
        results={
            "retrieval": {
                "recall_at_k": _avg(doc_recall),
                "chunk_recall_at_k": _avg(chunk_recall),
                "mrr": _avg(mrr),
                "top_k": top_k or s.retrieval_top_k,
                "avg_chunks_retrieved": total_chunks / len(cases) if cases else 0,
            },
            "answer": {
                "expected_fact_hit_rate": _avg(fact_hits),
                "unanswerable_refusal_rate": (_avg(refusals) if refusals else None),
                "citation_validity_rate": _avg(cite_ok),
                "note": "Fact hit rate is a deterministic string-match signal, not proof of factual correctness.",
            },
            "cases": details,
        },
        latency_ms_avg=_avg(lat),
    )
    db.add(run)
    db.commit()
    return run


def _avg(xs):
    return round(statistics.mean(xs), 4) if xs else 0.0


def _ms() -> int:
    import time
    return int(time.monotonic() * 1000)


def write_reports(run: EvaluationRun, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    s = get_settings()
    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "evaluation_report.md"
    payload = {
        "run_id": run.id,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "embedder": run.embedder,
        "retriever_mode": run.retriever_mode,
        "cases": run.cases_total,
        "metrics": run.results,
        "avg_latency_ms": run.latency_ms_avg,
        "environment": {"embedding_provider": s.embedding_provider, "llm_provider": s.llm_provider},
    }
    json_path.write_text(json.dumps(payload, indent=2))
    r = run.results
    md_path.write_text(
        "# DocuMind AI — Evaluation report\n\n"
        f"- Embedder: `{run.embedder}` · Retriever: `{run.retriever_mode}` · Cases: {run.cases_total}\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Retrieval Recall@k (documents) | {r['retrieval']['recall_at_k']} |\n"
        f"| Retrieval Recall@k (chunks) | {r['retrieval'].get('chunk_recall_at_k')} |\n"
        f"| MRR (chunks) | {r['retrieval']['mrr']} |\n"
        f"| Expected-fact hit rate | {r['answer']['expected_fact_hit_rate']} |\n"
        f"| Unanswerable refusal rate | {r['answer']['unanswerable_refusal_rate']} |\n"
        f"| Citation validity | {r['answer']['citation_validity_rate']} |\n"
        f"| Avg end-to-end latency | {run.latency_ms_avg} ms |\n\n"
        "Fact hit rate is a deterministic string-match signal collected from actual runs; "
        "it is an evaluation signal, not proof of factual correctness.\n"
    )
    return json_path, md_path
