"""OpenCode client: dynamic model discovery + grounded generation.

Talks to a locally running OpenCode headless server (`opencode serve`). The
server holds its own provider credentials; this app never reads or stores
secrets and never lets the browser talk to OpenCode directly.

Discovery uses GET /config/providers (documented by the installed version).
Generation uses the per-message API documented by the installed version:
POST /session then POST /session/{id}/message with
{model: {providerID, modelID}, agent, system, parts: [{type: "text", text}]}.
The call is synchronous and returns info + parts.

Only statuses backed by catalogue metadata are classified: a model is
"free" when the catalogue reports a cost object of 0 for input AND output
AND the exposed id is a free offering, "paid" when costs are non-zero, and
"unknown" when those signals are absent or inconsistent (e.g. an unusual
zero-cost model without a free id). Pricing is never guessed.
"""
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class OpenCodeError(RuntimeError):
    """Sanitized error raised to callers; never carries secrets."""


@dataclass
class ModelInfo:
    id: str
    provider_id: str
    name: str
    pricing: str  # "free" | "paid" | "unknown"


@dataclass
class GenerationResult:
    text: str
    model_id: str
    provider_id: str


class OpenCodeClient:
    """Small HTTP client over the server's documented JSON API.

    instantiate a new client per request-time call; the cache in
    get_client() only exists so tests can patch a single seam.
    """

    def __init__(self, base_url: str, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._models_cache: tuple[float, list[ModelInfo]] | None = None

    # ---------------------------------------------------------------- plumbing
    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            # Keep messages generic; response bodies may echo internal state.
            kind = {400: "invalid request", 401: "authentication", 403: "authorization",
                    410: "model unavailable", 429: "rate limited"}.get(e.code, "server")
            raise OpenCodeError(f"OpenCode {kind} error (HTTP {e.code})") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            raise OpenCodeError("OpenCode is not reachable") from e
        except (ValueError, KeyError) as e:  # malformed responses
            raise OpenCodeError("OpenCode returned a malformed response") from e

    # ---------------------------------------------------------------- catalogue
    def list_models(self, fresh: bool = False, cache_seconds: int = 30) -> list[ModelInfo]:
        now = time.monotonic()
        if not fresh and self._models_cache and now - self._models_cache[0] < cache_seconds:
            return self._models_cache[1]
        data = self._request("GET", "/config/providers")
        out: list[ModelInfo] = []
        for prov in data.get("providers") or []:
            pid = prov.get("id") or ""
            for mid, m in (prov.get("models") or {}).items():
                if not isinstance(m, dict) or not mid:
                    continue
                out.append(ModelInfo(
                    id=mid, provider_id=pid,
                    name=m.get("name") or mid,
                    pricing=_classify(mid, m),
                ))
        self._models_cache = (now, out)
        return out

    # ---------------------------------------------------------------- generation
    def generate(self, provider_id: str, model_id: str, system: str, user: str,
                 agent: str = "build") -> GenerationResult:
        # The headless server's documented API is POST /session (the v2
        # browser API lives under /api and is not what `opencode serve`
        # exposes for generation). Model/agent belong on the message call.
        sess = self._request("POST", "/session", {"title": "DocuMind answer"})
        sid = sess.get("data", sess).get("id")
        if not sid:
            raise OpenCodeError("OpenCode did not return a session id")
        try:
            resp = self._request("POST", f"/session/{sid}/message", {
                "model": {"providerID": provider_id, "modelID": model_id},
                "agent": agent,
                "system": system,
                "parts": [{"type": "text", "text": user}],
            })
        finally:
            try:
                self._request("DELETE", f"/session/{sid}")
            except OpenCodeError:
                pass
        info = resp.get("info") or {}
        text = "\n".join(
            p.get("text", "") for p in (resp.get("parts") or [])
            if isinstance(p, dict) and p.get("type") == "text"
        ).strip()
        if info.get("error") or info.get("finish") != "stop" or not text:
            err = (info.get("error") or {})
            msg = err.get("data", {}).get("message") if isinstance(err.get("data"), dict) else None
            if not msg:
                msg = err.get("message") or "no usable response"
            raise OpenCodeError(_sanitize(msg))
        return GenerationResult(text=text, model_id=model_id, provider_id=provider_id)


def _classify(model_id: str, meta: dict) -> str:
    cost = meta.get("cost") or {}
    zero = cost.get("input") == 0 and cost.get("output") == 0
    is_free_id = "free" in model_id
    if zero and is_free_id:
        return "free"
    if (cost.get("input") or 0) > 0 or (cost.get("output") or 0) > 0:
        return "paid"
    return "unknown"


def _sanitize(msg: str) -> str:
    """Strip provider-internal detail (stack traces, keys, URLs)."""
    msg = msg.split("\n")[0]
    words = []
    for w in msg.split():
        if w.lower().startswith(("bearer", "api", "sk-", "key")) or "://" in w:
            continue
        words.append(w)
    return " ".join(words)[:240]


def free_models(models: list[ModelInfo], allowed: list[str] | None = None) -> list[ModelInfo]:
    allowed = None if allowed in (None, []) else list(allowed)
    def ok(m: ModelInfo) -> bool:
        return m.pricing == "free" and (allowed is None or m.id in allowed)
    return [m for m in models if ok(m)]
