"""Unit tests: chunking, citation validation, RRF fusion, rate limiting."""
from app.rag.chunking import chunk_pages, rrf_fuse
from app.rag.pipeline import Passage, build_context, validate_citations
from app.security.security import rate_limiter


def test_chunk_pages_preserves_page_metadata():
    long = "word " * 500
    chunks = chunk_pages([{"text": long, "page_number": 3, "section": "S"}])
    assert all(c["page_number"] == 3 and c["section"] == "S" for c in chunks)
    assert len(chunks) > 1


def test_chunk_pages_small_page_single():
    chunks = chunk_pages([{"text": "short text", "page_number": 1, "section": ""}])
    assert len(chunks) == 1


def test_rrf_fusion_prefers_common_items():
    fused = rrf_fuse(["a", "b", "c"], ["b", "d"])
    assert fused[0] == "b"


def test_citation_validation_strips_invalid_ids():
    p1 = Passage(chunk_id="c1", document_id="d1", document_name="r.txt", text="Alpha.", page_number=1, section="", similarity=0.9, src_index=1)
    answer = "Fact one. [src:1] Fake fact. [src:7]"
    cites, sufficient, clean = validate_citations(answer, [p1])
    assert "[src:1]" not in clean and "[src:7]" not in clean
    assert len(cites) == 1 and cites[0]["chunk_id"] == "c1"
    assert sufficient is True


def test_insufficient_evidence_flag():
    p1 = Passage(chunk_id="c1", document_id="d1", document_name="r.txt", text="Alpha.", page_number=1, section="", similarity=0.9, src_index=1)
    cites, sufficient, clean = validate_citations("ANSWER_INSUFFICIENT_EVIDENCE: not enough info", [p1])
    assert sufficient is False
    assert "ANSWER_INSUFFICIENT" not in clean


def test_context_marks_sources_untrusted():
    p1 = Passage(chunk_id="c", document_id="d", document_name="x.md", text="secret", page_number=2, section="Intro", similarity=0.8, src_index=1)
    ctx = build_context([p1], "what?")
    assert "<source>secret</source>" in ctx and "(document: x.md, page 2" in ctx


def test_rate_limiter_blocks_after_limit():
    rate_limiter._hits.clear()
    ok = all(rate_limiter.check("t", "k", limit=3) for _ in range(3))
    blocked = not rate_limiter.check("t", "k", limit=3)
    assert ok and blocked
