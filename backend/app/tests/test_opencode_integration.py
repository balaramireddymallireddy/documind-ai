"""OpenCode integration + automatic deterministic fallback tests.

All generation and discovery happens against a fake client (no network);
a tiny embedded fake catalogue matches the real shapes returned by the
installed OpenCode server (GET /config/provider(s) style).
"""
import io
import json
import urllib.error
import urllib.request

import pytest

from app.core.config import get_settings
from app.rag.pipeline import (
    Passage,
    generate_grounded,
    resolve_auto,
    validate_citations,
)
from app.services import opencode as oc

CATALOG = [
    oc.ModelInfo(id="glm-5.3-flash-free", provider_id="opencode", name="GLM 5.3 Flash (Free)", pricing="free"),
    oc.ModelInfo(id="beam-free", provider_id="opencode", name="Beam (Free)", pricing="free"),
    oc.ModelInfo(id="big-pickle", provider_id="opencode", name="Big Pickle", pricing="unknown"),
    oc.ModelInfo(id="pro-max-1", provider_id="opencode", name="Pro Max", pricing="paid"),
]


class FakeClient:
    """Mimics OpenCodeClient without network access."""
    failures = 0  # generation failures before success
    gen_text = "The fee is GBP 5. [src:1]"
    list_error: Exception | None = None
    calls: list = []

    def __init__(self, base_url, timeout=30):
        pass

    def list_models(self, fresh=False, cache_seconds=30):
        if FakeClient.list_error:
            raise FakeClient.list_error
        return list(CATALOG)

    def generate(self, provider_id, model_id, system, user, agent="build"):
        FakeClient.calls.append({"provider": provider_id, "model": model_id, "system": system, "user": user})
        if FakeClient.failures:
            FakeClient.failures -= 1
            raise oc.OpenCodeError("OpenCode server error (HTTP 500)")
        return oc.GenerationResult(text=FakeClient.gen_text, model_id=model_id, provider_id=provider_id)

    def close(self):
        pass


def make_passages(org_text="The fee is GBP 5 per month.", other_text="Meteorology report from 2021."):
    return [
        Passage(chunk_id="c1", document_id="d1", document_name="fee_doc.txt",
                text=org_text, page_number=3, section="fees", similarity=0.9, src_index=1),
        Passage(chunk_id="c2", document_id="d2", document_name="old_doc.txt",
                text=other_text, page_number=None, section="", similarity=0.4, src_index=2),
    ]


@pytest.fixture
def ai_settings(monkeypatch):
    FakeClient.calls = []
    FakeClient.failures = 0
    FakeClient.gen_text = "The fee is GBP 5. [src:1]"
    FakeClient.list_error = None
    monkeypatch.setattr(oc, "OpenCodeClient", FakeClient)
    s = get_settings()
    monkeypatch.setattr(s, "llm_provider", "opencode")
    monkeypatch.setattr(s, "opencode_default_model", "")
    monkeypatch.setattr(s, "opencode_allowed_models", [])
    return s


def _class(result):
    return result.generation_mode


# ---------------------------------------------------------------- discovery

def test_classification_follows_metadata_only():
    info = oc.ModelInfo(id="x", provider_id="p", name="X", pricing="free")
    paid = {"cost": {"input": 1.0, "output": 2.0}}
    zfree = {"cost": {"input": 0, "output": 0}}
    znomark = {"cost": {"input": 0, "output": 0}}
    assert oc._classify("m-free", paid) == "paid"
    assert oc._classify("glm-5.3-flash-free", zfree) == "free"
    # zero cost without a free id stays unknown — never mislabeled
    assert oc._classify("big-pickle", znomark) == "unknown"


def test_catalog_parse_from_provider_shape():
    raw = {"providers": [{"id": "opencode", "models": {
        "glm-5.3-flash-free": {"name": "GLM", "cost": {"input": 0, "output": 0}},
        "big-pickle": {"name": "BP", "cost": {"input": 0, "output": 0}},
        "skipped-bad": "not-a-dict",
        "": {},
    }}]}
    client = oc.OpenCodeClient("http://127.0.0.1:39999")
    client._request = lambda method, path, payload=None: raw
    models = client.list_models(fresh=True)
    ids = [m.id for m in models]
    assert ids == ["glm-5.3-flash-free", "big-pickle"]
    assert models[0].pricing == "free"
    assert models[1].pricing == "unknown"


def test_connection_failure_sanitized():
    client = oc.OpenCodeClient("http://127.0.0.1:39999")  # nothing listens here
    with pytest.raises(oc.OpenCodeError) as ei:
        client.list_models(fresh=True)
    assert "reachable" in str(ei.value)


def test_generate_uses_documented_session_endpoints():
    client = oc.OpenCodeClient("http://127.0.0.1:39999")
    calls = []

    def fake_request(method, path, payload=None):
        calls.append((method, path, payload))
        if method == "POST" and path == "/session":
            return {"id": "sess-1"}
        if method == "POST" and path == "/session/sess-1/message":
            return {"info": {"finish": "stop"}, "parts": [{"type": "text", "text": "grounded"}]}
        return {}

    client._request = fake_request
    result = client.generate("provider-1", "model-1", "system", "question")
    assert result.text == "grounded"
    assert calls[0][:2] == ("POST", "/session")
    assert calls[1][:2] == ("POST", "/session/sess-1/message")
    assert calls[2][:2] == ("DELETE", "/session/sess-1")
    assert calls[1][2]["model"] == {"providerID": "provider-1", "modelID": "model-1"}


def test_empty_catalogue_handled(ai_settings):
    class Empty(FakeClient):
        def list_models(self, fresh=False, cache_seconds=30):
            return []
    orig = oc.OpenCodeClient
    oc.OpenCodeClient = lambda *a, **kw: Empty("", 0)
    try:
        passages = make_passages()
        raw, res = generate_grounded(passages, "What is the fee?", None)
    finally:
        oc.OpenCodeClient = orig
    assert _class(res) == "fallback"
    assert "GBP 5" in raw


# ---------------------------------------------------------------- generation

def test_valid_model_invoked_with_retrieved_context(ai_settings):
    passages = make_passages()
    raw, res = generate_grounded(passages, "What is the fee?", None, model_pref="glm-5.3-flash-free")
    assert len(FakeClient.calls) == 1
    call = FakeClient.calls[0]
    assert call["model"] == "glm-5.3-flash-free"
    assert "[src:1]" in call["system"] or "src" in call["system"]
    assert "[src:1] (document: fee_doc.txt" in call["user"]
    assert "GBP 5" in call["user"]
    assert call["user"].endswith("\n\nQuestion: What is the fee?")
    assert _class(res) == "ai"
    assert res.generation_model == "glm-5.3-flash-free"


def test_generation_failure_triggers_deterministic_fallback(ai_settings):
    passages = make_passages()
    FakeClient.failures = 2
    raw, res = generate_grounded(passages, "What is the fee?", None, model_pref="glm-5.3-flash-free")
    assert _class(res) == "fallback"
    assert res.generation_notice
    assert "GBP 5" in raw  # deterministic answer, same retrieved evidence


def test_malformed_empty_response_triggers_fallback(ai_settings):
    passages = make_passages()
    FakeClient.gen_text = ""
    raw, res = generate_grounded(passages, "What is the fee?", None, model_pref="beam-free")
    assert _class(res) == "fallback"
    assert "GBP 5" in raw


def test_uncited_ai_answer_fails_grounding_and_falls_back(ai_settings):
    passages = make_passages()
    FakeClient.gen_text = "The fee is GBP 5."  # no valid citation marker
    raw, res = generate_grounded(passages, "What is the fee?", None, model_pref="beam-free")
    assert _class(res) == "fallback"


def test_ai_refusal_passes_through_as_insufficient(ai_settings):
    passages = make_passages()
    FakeClient.gen_text = "ANSWER_INSUFFICIENT_EVIDENCE: The passages do not say. [src:1]"
    raw, res = generate_grounded(passages, "What is the shrimp population?", None, model_pref="beam-free")
    assert _class(res) == "ai"
    citations, sufficient, clean = validate_citations(raw, passages)
    assert not sufficient


def test_ai_refusal_with_leading_whitespace_is_respected_not_replaced(ai_settings):
    passages = make_passages()
    FakeClient.gen_text = "  ANSWER_INSUFFICIENT_EVIDENCE: The passages do not say."
    raw, res = generate_grounded(passages, "What is the shrimp population?", None, model_pref="beam-free")
    assert _class(res) == "ai"
    citations, sufficient, clean = validate_citations(raw, passages)
    assert sufficient is False
    assert citations == []
    assert "ANSWER_INSUFFICIENT" not in clean


def test_deterministic_mode_never_opens_opencode(ai_settings):
    passages = make_passages()
    raw, res = generate_grounded(passages, "What is the fee?", None, model_pref="deterministic")
    assert FakeClient.calls == []
    assert _class(res) == "deterministic"
    assert "GBP 5" in raw


def test_automatic_never_selects_paid_or_unknown(ai_settings):
    best = resolve_auto(CATALOG, "", [])
    assert best == "glm-5.3-flash-free"
    assert best != "big-pickle" and best != "pro-max-1"


def test_invalid_model_selection_rejected_via_fallback_notice(ai_settings):
    passages = make_passages()
    raw, res = generate_grounded(passages, "What is the fee?", None, model_pref="no-such-model")
    assert _class(res) == "fallback"
    assert "not in the available catalogue" in res.generation_notice


def test_list_failure_in_automatic_mode_falls_back(ai_settings):
    passages = make_passages()
    FakeClient.list_error = oc.OpenCodeError("OpenCode is not reachable")
    raw, res = generate_grounded(passages, "What is the fee?", None)
    assert _class(res) == "fallback"
    assert "GBP 5" in raw
    assert res.generation_notice


def test_allowed_list_confines_selection(ai_settings):
    monkey = ai_settings
    monkey.opencode_allowed_models = ["beam-free"]
    passages = make_passages()
    raw, res = generate_grounded(passages, "What is the fee?", None, model_pref="glm-5.3-flash-free")
    assert _class(res) == "fallback"
    assert "not in the available catalogue" in res.generation_notice
    best = resolve_auto(CATALOG, "", ["beam-free"])
    assert best == "beam-free"


# ------------------------------------------------------- transport failures

class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_client_timeout_is_sanitized_as_unreachable(monkeypatch):
    def timeout(*_a, **_kw):
        raise TimeoutError("timed out after 1s")

    monkeypatch.setattr(urllib.request, "urlopen", timeout)
    client = oc.OpenCodeClient("http://127.0.0.1:39999", timeout=1)
    with pytest.raises(oc.OpenCodeError) as exc:
        client.list_models(fresh=True)
    assert "reachable" in str(exc.value)


def test_client_malformed_json_is_reported_without_leaking_the_body(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *_a, **_kw: _FakeResponse(b'{"providers": [oops')
    )
    client = oc.OpenCodeClient("http://127.0.0.1:39999")
    with pytest.raises(oc.OpenCodeError) as exc:
        client.list_models(fresh=True)
    assert "malformed" in str(exc.value)
    assert "oops" not in str(exc.value)


def test_client_http_error_is_classified_and_does_not_echo_the_body(monkeypatch):
    def rate_limited(*_a, **_kw):
        raise urllib.error.HTTPError(
            "http://127.0.0.1:39999/config/providers", 429, "Too Many Requests",
            {}, io.BytesIO(b'{"api_key": "sk-secret-value"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", rate_limited)
    client = oc.OpenCodeClient("http://127.0.0.1:39999")
    with pytest.raises(oc.OpenCodeError) as exc:
        client.list_models(fresh=True)
    message = str(exc.value)
    assert "429" in message and "rate limited" in message
    assert "sk-secret-value" not in message


def test_models_endpoint_lists_catalogue_without_secrets(client, authed, monkeypatch):
    import app.api.v1.models as models_api

    monkeypatch.setattr(models_api, "OpenCodeClient", FakeClient)
    monkeypatch.setattr(get_settings(), "llm_provider", "opencode")

    body = client.get("/api/v1/models", headers=authed["headers"]).json()
    assert body["available"] is True
    assert body["generation_provider"] == "opencode"
    assert {m["id"] for m in body["models"]} == {m.id for m in CATALOG}
    assert "glm-5.3-flash-free" in body["free_models"]
    assert "big-pickle" not in body["free_models"]
    assert "pro-max-1" not in body["free_models"]
    assert "api_key" not in json.dumps(body).lower()


def test_models_endpoint_reports_unavailable_catalogue_safely(client, authed, monkeypatch):
    import app.api.v1.models as models_api

    FakeClient.list_error = oc.OpenCodeError("OpenCode is not reachable")
    monkeypatch.setattr(models_api, "OpenCodeClient", FakeClient)
    monkeypatch.setattr(get_settings(), "llm_provider", "opencode")
    try:
        body = client.get("/api/v1/models", headers=authed["headers"]).json()
    finally:
        FakeClient.list_error = None
    assert body["available"] is False
    assert body["models"] == []
    assert "reachable" in body["error"]
