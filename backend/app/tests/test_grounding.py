"""Grounding gate for OpenAI-compatible providers.

The OpenCode path already refuses an AI answer that cites no retrieved source.
These tests keep the OpenAI-compatible path consistent: uncited text must fall
back to deterministic extraction rather than being presented as grounded.
"""
from app.core.config import get_settings
from app.rag import pipeline as pipe
from app.rag.pipeline import Passage, answer_question, generate_grounded, validate_citations
from app.rag.providers import ProviderError

PASSAGES = [
    Passage(
        chunk_id="c1",
        document_id="d1",
        document_name="fees.txt",
        text="The fee is GBP 5 per month.",
        page_number=1,
        section="Fees",
        similarity=0.9,
        src_index=1,
    )
]


def _configure(monkeypatch, answer: str):
    s = get_settings()
    monkeypatch.setattr(s, "llm_provider", "openai_compatible")
    monkeypatch.setattr(s, "llm_base_url", "https://example.invalid")
    monkeypatch.setattr(s, "llm_api_key", "test-key")
    monkeypatch.setattr(pipe, "chat_completion", lambda system, user, stream_cb=None: answer)
    return s


def test_uncited_ai_answer_falls_back_to_deterministic(monkeypatch):
    _configure(monkeypatch, "The fee is GBP 5.")
    raw, result = generate_grounded(PASSAGES, "What is the fee?", None)
    assert result.generation_mode == "fallback"
    assert "cited no retrieved source" in result.generation_notice
    assert "GBP 5" in raw


def test_invalid_citation_only_also_falls_back(monkeypatch):
    _configure(monkeypatch, "The fee is GBP 5. [src:9]")
    _raw, result = generate_grounded(PASSAGES, "What is the fee?", None)
    assert result.generation_mode == "fallback"


def test_validly_cited_ai_answer_is_kept(monkeypatch):
    _configure(monkeypatch, "The fee is GBP 5 per month. [src:1]")
    raw, result = generate_grounded(PASSAGES, "What is the fee?", None)
    assert result.generation_mode == "ai"
    citations, sufficient, _clean = validate_citations(raw, PASSAGES)
    assert sufficient is True
    assert [c["src_index"] for c in citations] == [1]


def test_refusal_with_leading_whitespace_is_insufficient(monkeypatch):
    _configure(monkeypatch, "  ANSWER_INSUFFICIENT_EVIDENCE: the passages do not say.")
    raw, result = generate_grounded(PASSAGES, "What is the fee?", None)
    assert result.generation_mode == "ai"
    _citations, sufficient, _clean = validate_citations(raw, PASSAGES)
    assert sufficient is False


def test_deterministic_fallback_handles_newline_separated_headings():
    from app.rag.providers import _mock_answer

    context = (
        "[src:1] (document: notes.md, section: Astronomy)\n"
        "<source># Astronomy\n\nMars has two moons. Phobos and Deimos orbit Mars.\n\n"
        "Jupiter is the largest planet.</source>\n\nQuestion: How many moons does Mars have?"
    )
    answer = _mock_answer(context)
    assert "two moons" in answer
    assert "[src:1]" in answer


def test_generation_provider_failure_returns_no_citations(monkeypatch):
    monkeypatch.setattr(pipe, "build_passages", lambda *a, **kw: PASSAGES)

    def boom(*_a, **_kw):
        raise ProviderError("provider down")

    monkeypatch.setattr(pipe, "generate_grounded", boom)
    result = answer_question(object(), "user-1", "What is the fee?")
    assert result.evidence_sufficient is False
    assert result.citations == []
    assert result.answer == "Confidence: generation unavailable."
