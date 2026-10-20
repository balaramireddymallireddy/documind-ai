"""Safe-to-disclose model/provider status for the frontend. No secrets."""

from app.core.config import get_settings


def get_settings_public() -> dict:
    s = get_settings()
    def status(provider: str, base_url: str, api_key: str, label_real: str) -> dict:
        if provider == "mock":
            return {"provider": "mock", "configured": True, "mode": "deterministic mock (development/testing only)"}
        ok = bool(base_url and api_key)
        return {"provider": label_real, "configured": ok,
                "mode": "real provider" if ok else "not configured — set base URL and API key"}
    return {
        "llm": {"model": s.llm_model if s.llm_provider != "mock" else "mock-answer-1", **status(s.llm_provider, s.llm_base_url, s.llm_api_key, "openai_compatible")},
        "embedding": {"model": s.embedding_model if s.embedding_provider != "mock" else "mock-embed-1", "dimensions": s.embedding_dimensions, **status(s.embedding_provider, s.embedding_base_url, s.embedding_api_key, "openai_compatible")},
        "reranking": {"provider": s.rerank_provider, "configured": s.rerank_provider == "none" or s.llm_provider != "mock"},
        "limits": {"max_upload_mb": s.max_upload_mb, "allowed_extensions": s.allowed_extensions},
    }
