"""Provider interfaces: embeddings, LLM, rerank.

Embedding providers:
- "mock": deterministic, dependency-free hash embeddings used for tests/dev.
- "sentence_transformers": a local open-source sentence-embedding model
  (default ``sentence-transformers/all-MiniLM-L6-v2``, 384 dimensions). The
  optional dependency is imported and the weights are loaded lazily, on the
  first embedding call only; importing this module or running the test suite
  never downloads or loads a model.
- "openai_compatible": any OpenAI-style embeddings API, configured via
  EMBEDDING_BASE_URL / EMBEDDING_API_KEY.

Every stored vector carries a signature describing the vector space that
produced it, and retrieval only compares vectors with a compatible signature.
The contract (see docs/RAG_PIPELINE.md):

* ``provider:model:dimensions`` - the original (generation-1) form, kept
  byte-for-byte for the providers whose vector space has no endpoint identity:
  ``mock`` and ``sentence_transformers``. An upgrade therefore never
  invalidates an index that is provably in the same space.
* ``v2:provider:model:dimensions:endpoint`` - ``openai_compatible``, where the
  base URL is part of the identity. The same model name at the same width can
  be served by two gateways that produce incompatible vectors.

The endpoint component is a canonical URL: scheme/host/port/path only. User
info, query strings and fragments are dropped, and the request never logs the
raw value, so credentials and API tokens can never leak into the signature.
"""
import hashlib
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.config import get_settings


class ProviderError(RuntimeError):
    pass


#: Question and sentence words that carry no retrieval signal. Shared with
#: the deterministic answer engine so both agree on what a content term is.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in",
    "on", "for", "and", "or", "do", "does", "did", "what", "which", "how",
    "when", "who", "whom", "s", "t", "it", "its", "this", "that",
    "have", "has", "had",
}


# ---------------------------------------------------------------- embeddings

_ST_MODELS: dict[str, object] = {}
_ST_LOAD_LOCK = threading.Lock()

#: ``documents.embedding_model`` / ``document_chunks.embedding_model`` are
#: VARCHAR(200); a signature must never be truncated into a collision.
MAX_SIGNATURE_LENGTH = 200
SIGNATURE_VERSION_PREFIX = "v2"
#: Providers whose vector space depends on *where* the model is served.
ENDPOINT_IDENTITY_PROVIDERS = frozenset({"openai_compatible"})


@dataclass(frozen=True)
class EmbeddingIdentity:
    """The vector space the application is configured to write and compare."""

    provider: str
    model: str
    dimensions: int
    endpoint: str = ""  # canonical base URL; "" when it is not identity-bearing
    version: int = 1  # 1 = provider:model:dimensions, 2 = endpoint-aware

    @property
    def signature(self) -> str:
        return _compose_signature(self)

    @property
    def legacy_signature(self) -> str:
        """Generation-1 spelling, without any endpoint information."""
        return f"{self.provider}:{self.model}:{self.dimensions}"


def _escape_component(value: str) -> str:
    """Keep a signature unambiguous: ':' separates fields, '%' escapes."""
    return (
        (value or "")
        .strip()
        .replace("%", "%25")
        .replace(":", "%3A")
        .replace("|", "%7C")
    )


def _short_digest(value: str) -> str:
    """Stable, secret-free stand-in for a component too long to store."""
    return "sha256-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _unparsed_endpoint(raw: str) -> str:
    """A malformed base URL still gets a deterministic, secret-free identity."""
    return "unparsed:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def canonical_embedding_endpoint(url: str | None) -> str:
    """Reduce an embedding base URL to the part that identifies the service.

    Kept: scheme (lower-cased), host (lower-cased, IPv6 brackets preserved),
    non-default port, and the path with duplicate/trailing slashes removed.

    Dropped on purpose: user info (``user:password@``), the entire query string
    and the fragment. API keys and gateway tokens live there, and a signature is
    stored, compared and shown to users; it must never carry a secret. The
    consequence is documented: endpoints that differ only by a query parameter
    (for example ``?api-version=...``) share an identity, so such a version
    selector belongs in the path. The path itself is identity-bearing and is
    kept as-is, so a credential must never be placed in it: send credentials in
    the ``Authorization`` header (EMBEDDING_API_KEY), not in the URL.

    Equivalent spellings normalize to the same string:
    ``HTTPS://API.OpenAI.com:443/v1/`` and ``https://api.openai.com/v1``.
    """
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urllib.parse.urlsplit(raw)
        host = (parts.hostname or "").lower().rstrip(".")
        port = parts.port
    except ValueError:
        return _unparsed_endpoint(raw)
    if not parts.scheme or not host:
        return _unparsed_endpoint(raw)
    scheme = parts.scheme.lower()
    if ":" in host:  # IPv6 literal: urlsplit strips the brackets
        host = f"[{host}]"
    default_port = {"http": 80, "https": 443}.get(scheme)
    netloc = host if port is None or port == default_port else f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", parts.path or "").rstrip("/")
    return f"{scheme}://{netloc}{path}"


def _compose_signature(identity: EmbeddingIdentity) -> str:
    provider = _escape_component(identity.provider)
    model = _escape_component(identity.model)
    dims = int(identity.dimensions)
    if identity.provider not in ENDPOINT_IDENTITY_PROVIDERS:
        # Generation-1 spelling, byte-identical to what earlier releases wrote.
        signature = f"{provider}:{model}:{dims}"
        if len(signature) > MAX_SIGNATURE_LENGTH:
            signature = f"{provider}:{_short_digest(identity.model)}:{dims}"
        return signature
    signature = f"{SIGNATURE_VERSION_PREFIX}:{provider}:{model}:{dims}:{identity.endpoint}"
    if len(signature) > MAX_SIGNATURE_LENGTH:
        signature = (
            f"{SIGNATURE_VERSION_PREFIX}:{provider}:{model}:{dims}:"
            f"{_short_digest(identity.endpoint)}"
        )
    if len(signature) > MAX_SIGNATURE_LENGTH:
        signature = (
            f"{SIGNATURE_VERSION_PREFIX}:{provider}:{_short_digest(identity.model)}:{dims}:"
            f"{_short_digest(identity.endpoint)}"
        )
    return signature


def embedding_identity() -> EmbeddingIdentity:
    """Resolve the configured vector space, including the endpoint where it matters."""
    s = get_settings()
    provider = (s.embedding_provider or "").strip().lower()
    endpoint = ""
    if provider in ENDPOINT_IDENTITY_PROVIDERS:
        endpoint = canonical_embedding_endpoint(s.embedding_base_url)
    return EmbeddingIdentity(
        provider=provider,
        model=(s.embedding_model or "").strip(),
        dimensions=int(s.embedding_dimensions),
        endpoint=endpoint,
        version=2 if provider in ENDPOINT_IDENTITY_PROVIDERS else 1,
    )


def embedding_signature() -> str:
    """Identity of the vector space the application is configured to use.

    Stored with every document and chunk and checked before any cosine
    comparison. Provider, model, dimensions and (for OpenAI-compatible APIs)
    the canonical endpoint are all part of the identity: changing any of them
    is a different vector space and requires a re-index, never a silent mix.
    """
    return embedding_identity().signature


def accepted_embedding_signatures() -> list[str]:
    """Stored signatures that may be compared with the current query vector.

    Normally exactly one. ``EMBEDDING_TRUST_LEGACY_SIGNATURES=true`` also
    accepts the endpoint-less generation-1 spelling for an OpenAI-compatible
    deployment: an explicit operator assertion that the vectors already stored
    were produced by the endpoint now configured. Without it those rows are
    reported as needing a re-index, because the endpoint they were built
    against was never recorded and cannot be verified.
    """
    identity = embedding_identity()
    accepted = [identity.signature]
    if identity.version > 1 and get_settings().embedding_trust_legacy_signatures:
        legacy = identity.legacy_signature
        if legacy not in accepted:
            accepted.append(legacy)
    return accepted


def legacy_null_identity_compatible() -> bool:
    """Whether unversioned (NULL) legacy chunks belong to this vector space.

    Every vector written before signatures existed was produced by the mock
    hash embedder, which was the only provider that existed then. Those rows
    stay searchable under the mock provider; under a real provider they are a
    different vector space and are reported as ``unversioned-legacy``.
    """
    return get_settings().embedding_provider == "mock"


def _unescape_component(value: str) -> str:
    """Reverse :func:`_escape_component` (percent escape last)."""
    return (
        (value or "")
        .replace("%3A", ":")
        .replace("%7C", "|")
        .replace("%25", "%")
    )


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def signature_fingerprint(signature: str | None) -> str:
    """Short stable digest of a full signature.

    Lets an API expose "same or different vector space?" without disclosing
    the signature itself, which for ``openai_compatible`` carries the endpoint.
    """
    if not signature:
        return ""
    return _fingerprint(signature)[:12]


def endpoint_fingerprint(endpoint: str | None) -> str:
    """Short stable digest of a canonical endpoint (never the URL itself)."""
    if not endpoint:
        return ""
    return _fingerprint(endpoint)[:8]


def parse_embedding_signature(stored: str | None) -> dict | None:
    """Decompose a stored signature into its components, or ``None``.

    Handles both generations: ``provider:model:dimensions`` (v1) and
    ``v2:provider:model:dimensions:endpoint``. Returns the raw components for
    internal decisions; user-facing text must use
    :func:`safe_signature_label`, which never prints the endpoint.
    """
    if not stored:
        return None
    if stored.startswith(f"{SIGNATURE_VERSION_PREFIX}:"):
        parts = stored.split(":", 4)
        if len(parts) != 5 or not parts[3].isdigit():
            return None
        return {
            "version": 2,
            "provider": _unescape_component(parts[1]),
            "model": _unescape_component(parts[2]),
            "dimensions": int(parts[3]),
            "endpoint": parts[4],
        }
    provider, sep, rest = stored.partition(":")
    model, sep2, dims = rest.rpartition(":")
    if not sep or not sep2 or not provider or not dims.isdigit():
        return None
    return {
        "version": 1,
        "provider": _unescape_component(provider),
        "model": _unescape_component(model),
        "dimensions": int(dims),
        "endpoint": "",
    }


def safe_embedding_label(provider: str, model: str, dimensions: int | None = None) -> str:
    """Provider/model/width summary that is safe for end users."""
    label = f"{provider} / {model}"
    if dimensions:
        label += f" ({int(dimensions)} dims)"
    return label


def safe_signature_label(stored: str | None) -> str:
    """User-facing label for a stored signature: no URL, no credentials.

    ``openai_compatible`` signatures carry the endpoint, which is deployment
    topology and must not be shown to document owners. The label keeps the
    provider, model and width, appends a short endpoint fingerprint so two
    services with the same model name stay distinguishable, and never prints a
    host, port or path. Operators who need the exact value use the re-index CLI
    plan, which is not exposed over HTTP.
    """
    if stored is None:
        return "unversioned legacy vectors"
    parsed = parse_embedding_signature(stored)
    if parsed is None:
        return "unrecognised embedding identity"
    label = safe_embedding_label(parsed["provider"], parsed["model"], parsed["dimensions"])
    if parsed["endpoint"]:
        label += f" | endpoint #{endpoint_fingerprint(parsed['endpoint'])}"
    elif parsed["provider"] in ENDPOINT_IDENTITY_PROVIDERS:
        label += " | endpoint unrecorded"
    return label


def describe_embedding_signature(stored: str | None) -> str:
    """Operator-facing label for a stored signature (may include the endpoint).

    Used by the re-index CLI and logs. HTTP responses must use
    :func:`safe_signature_label` instead.
    """
    if stored is None:
        return "unversioned-legacy"
    if stored.startswith(f"{SIGNATURE_VERSION_PREFIX}:"):
        return stored
    identity = embedding_identity()
    provider, _, rest = stored.partition(":")
    model, _, dims = rest.rpartition(":")
    if (
        identity.version > 1
        and provider == identity.provider
        and model in {identity.model, _escape_component(identity.model)}
        and dims.isdigit()
        and int(dims) == identity.dimensions
    ):
        # Same provider/model/width, but the endpoint was not recorded, so the
        # two vector spaces cannot be assumed equal. Only endpoint-aware
        # providers (openai_compatible) can be in this situation: for the
        # endpoint-free providers the signature is the complete identity and
        # there is nothing that could be missing.
        return f"{stored} (endpoint unrecorded)"
    return stored


def _load_sentence_transformer():
    """Load the local model once per process (lazy, lock-protected).

    Raises ProviderError with an actionable message when the optional package
    is missing or the weights cannot be loaded. It never falls back to the mock
    embedder: a deployment that asked for real embeddings must fail visibly
    rather than silently index hash vectors.
    """
    s = get_settings()
    key = f"{s.embedding_model}@{s.embedding_device}"
    with _ST_LOAD_LOCK:
        cached = _ST_MODELS.get(key)
        if cached is not None:
            return cached
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # optional dependency, base install stays light
            raise ProviderError(
                "EMBEDDING_PROVIDER=sentence_transformers requires the optional "
                "'sentence-transformers' package. Install it with "
                '`pip install -e "backend[embeddings]"` and warm the model once.'
            ) from e
        try:
            model = SentenceTransformer(
                s.embedding_model,
                device=s.embedding_device,
                local_files_only=s.embedding_local_files_only,
                trust_remote_code=False,
            )
        # Any loader failure (network, corrupt weights, CUDA) becomes the same
        # actionable provider error; the class name is enough detail.
        except Exception as e:
            raise ProviderError(
                f"Could not load embedding model {s.embedding_model!r} "
                f"({type(e).__name__}). Download the weights first, or set "
                "EMBEDDING_LOCAL_FILES_ONLY=false to allow fetching them."
            ) from e
        _ST_MODELS[key] = model
        return model


def _check_embedding_dimensions(vectors: list[list[float]]) -> None:
    """Refuse vectors that do not match EMBEDDING_DIMENSIONS.

    Storing them would make the index internally inconsistent and every later
    cosine comparison would either crash or be meaningless.
    """
    s = get_settings()
    expected = int(s.embedding_dimensions)
    for vec in vectors:
        if len(vec) != expected:
            raise ProviderError(
                f"Embedding model {s.embedding_model!r} produced {len(vec)}-dimensional "
                f"vectors but EMBEDDING_DIMENSIONS={expected}. Set "
                f"EMBEDDING_DIMENSIONS={len(vec)} and re-index the documents."
            )


def _sentence_transformer_embeddings(texts: list[str]) -> list[list[float]]:
    s = get_settings()
    model = _load_sentence_transformer()
    try:
        vectors = model.encode(
            texts,
            batch_size=max(1, int(s.embedding_batch_size)),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    # Same: never leak provider internals, but never fall back to mock either.
    except Exception as e:
        raise ProviderError(
            f"Embedding model {s.embedding_model!r} failed to encode text "
            f"({type(e).__name__})."
        ) from e
    out = [[float(x) for x in vec] for vec in vectors]
    _check_embedding_dimensions(out)
    return out


def preload_embedding_model() -> dict:
    """Load the configured model now and report how long it took.

    Used by the evaluation runner and the warm-up script so the first user
    request does not pay the load cost. Returns the signature, dimensions and
    load time; the model is cached for the process lifetime.
    """
    s = get_settings()
    t0 = time.monotonic()
    if s.embedding_provider == "sentence_transformers":
        model = _load_sentence_transformer()
        # sentence-transformers renamed this accessor; support both versions.
        accessor = "get_embedding_dimension"
        if not hasattr(model, accessor):
            accessor = "get_sentence_embedding_dimension"
        dims = int(getattr(model, accessor)())
    elif s.embedding_provider == "mock":
        dims = int(s.embedding_dimensions)
    else:
        dims = int(s.embedding_dimensions)
    return {
        "signature": embedding_signature(),
        "dimensions": dims,
        "load_ms": int((time.monotonic() - t0) * 1000),
    }


def clear_embedding_cache() -> None:
    """Drop loaded models (tests and explicit model swaps)."""
    with _ST_LOAD_LOCK:
        _ST_MODELS.clear()


def embedding_weights_available(model: str | None = None) -> tuple[bool, str]:
    """Cheap check that the configured model's weights are present locally.

    This never loads the model (loading MiniLM takes seconds and hundreds of
    megabytes), so it is safe to call from a readiness probe. The answer is a
    statement about the local filesystem/cache only: a remote provider cannot
    be checked without spending a request.
    """
    s = get_settings()
    name = (model or s.embedding_model or "").strip()
    if not name:
        return False, "no embedding model configured"
    local = Path(name).expanduser()
    if local.exists():
        return True, "local model path"
    if s.embedding_provider == "mock":
        return True, "deterministic mock embedder"
    if s.embedding_provider == "openai_compatible":
        if s.embedding_base_url and s.embedding_api_key:
            return True, "remote provider configured (not contacted)"
        return False, "EMBEDDING_BASE_URL / EMBEDDING_API_KEY are not set"
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False, "huggingface_hub is not installed"
    for filename in ("config.json", "model.safetensors", "pytorch_model.bin"):
        hit = try_to_load_from_cache(name, filename)
        if hit and isinstance(hit, str) and Path(hit).exists():
            return True, "weights found in the local Hugging Face cache"
    return False, "model weights are not in the local cache"


def check_embedding_provider_ready() -> dict:
    """Verify that the configured provider can produce vectors right now.

    Used before any re-index is allowed to start, so a broken provider is
    reported instead of silently degrading the corpus. The real provider is
    never swapped for the mock embedder: the mock is reported as what it is.
    """
    s = get_settings()
    provider = (s.embedding_provider or "").strip().lower()
    if provider == "mock":
        return {
            "ok": True,
            "provider": provider,
            "model": s.embedding_model,
            "detail": "deterministic mock embedder (development/testing only)",
        }
    if provider == "openai_compatible":
        if not (s.embedding_base_url and s.embedding_api_key):
            return {
                "ok": False,
                "provider": provider,
                "model": s.embedding_model,
                "detail": "EMBEDDING_BASE_URL and EMBEDDING_API_KEY are required",
            }
        return {
            "ok": True,
            "provider": provider,
            "model": s.embedding_model,
            "detail": "remote provider configured (not contacted)",
        }
    if provider != "sentence_transformers":
        return {
            "ok": False,
            "provider": provider,
            "model": s.embedding_model,
            "detail": f"unknown EMBEDDING_PROVIDER {provider!r}",
        }
    try:
        preload = preload_embedding_model()
    except ProviderError as exc:
        return {
            "ok": False,
            "provider": provider,
            "model": s.embedding_model,
            "detail": str(exc),
        }
    return {
        "ok": True,
        "provider": provider,
        "model": s.embedding_model,
        "load_ms": preload["load_ms"],
        "dimensions": preload["dimensions"],
        "detail": "model loaded",
    }


def _mock_embedding(text: str) -> list[float]:
    """Deterministic hashing embedding (bag-of-ngrams into fixed vector)."""
    dims = get_settings().embedding_dimensions
    vec = np.zeros(dims, dtype=np.float32)
    text = text.lower()
    for n in (1, 2, 3):
        for i in range(max(len(text) - n, 1)):
            h = int(hashlib.md5(text[i : i + n].encode()).hexdigest(), 16)
            vec[h % dims] += 1.0 if h % 2 else -1.0
    norm = float(np.linalg.norm(vec)) or 1.0
    return (vec / norm).tolist()


def _post_json(url: str, payload: dict, api_key: str, timeout: int) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:  # surface as provider failure, not a crash
        raise ProviderError(f"Provider request failed: {type(e).__name__}") from e


def embed_texts(texts: list[str], provider: str | None = None) -> list[list[float]]:
    s = get_settings()
    provider = provider or s.embedding_provider
    if not texts:
        return []
    if provider == "mock":
        return [_mock_embedding(t) for t in texts]
    if provider == "sentence_transformers":
        return _sentence_transformer_embeddings(texts)
    if provider != "openai_compatible":
        raise ProviderError(
            f"Unknown EMBEDDING_PROVIDER {provider!r}. Use 'sentence_transformers', "
            "'openai_compatible' or 'mock' (development/testing only)."
        )
    if not s.embedding_base_url or not s.embedding_api_key:
        raise ProviderError(
            "Embedding provider is not configured. Set EMBEDDING_BASE_URL and EMBEDDING_API_KEY."
        )
    out = []
    for text in texts:
        data = _post_json(
            f"{s.embedding_base_url}/v1/embeddings",
            {"model": s.embedding_model, "input": text},
            s.embedding_api_key,
            s.llm_timeout_seconds,
        )
        out.append(data["data"][0]["embedding"])
    _check_embedding_dimensions(out)
    return out


# ---------------------------------------------------------------- LLM

def chat_completion(system: str, user: str, stream_cb: Callable[[str], None] | None = None) -> str:
    """Generate one assistant reply. stream_cb, if given, is called with deltas."""
    s = get_settings()
    if s.llm_provider == "mock":
        return _mock_answer(user)
    if not s.llm_base_url or not s.llm_api_key:
        raise ProviderError("LLM provider is not configured. Set LLM_BASE_URL and LLM_API_KEY.")
    payload = {
        "model": s.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": s.max_answer_tokens,
        "stream": bool(stream_cb),
    }
    if stream_cb:
        _stream_completion(payload, stream_cb)
        return ""
    data = _post_json(f"{s.llm_base_url}/v1/chat/completions", payload, s.llm_api_key, s.llm_timeout_seconds)
    return data["choices"][0]["message"]["content"]


def _stream_completion(payload: dict, stream_cb: Callable[[str], None]) -> None:
    s = get_settings()
    req = urllib.request.Request(
        f"{s.llm_base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {s.llm_api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=s.llm_timeout_seconds) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    piece = json.loads(chunk)["choices"][0]["delta"].get("content", "")
                except Exception:  # noqa: BLE001 - a malformed SSE chunk is skipped
                    piece = ""
                if piece:
                    stream_cb(piece)
    except Exception as e:
        raise ProviderError(f"Provider stream failed: {type(e).__name__}") from e


# ------------------------------------------------------------- mock LLM

def _sentences(text: str) -> list[str]:
    return [m.strip() for m in re.split(r"(?<=[.!?])\s+", text.strip()) if m.strip()]


def _norm(t: str) -> str:
    # Replace punctuation/newlines with spaces: dropping them concatenates
    # words across line breaks ("Astronomy\n\nMars" -> "astronomymars") and
    # makes the deterministic fallback miss the sentence that answers.
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _mock_answer(user_content: str) -> str:
    """Deterministic grounded answer. Also serves as the automatic fallback
    answer generator for real providers (same retrieval context, zero
    external dependencies)."""
    srcs = re.findall(r"\[src:(\d+)\].*?<source>(.*?)</source>", user_content, re.DOTALL)
    q_match = re.search(r"^Question:\s*(.+)$", user_content, re.MULTILINE)
    question = _norm(q_match.group(1)) if q_match else ""
    if not srcs:
        return "ANSWER_INSUFFICIENT_EVIDENCE: No passages were retrieved for this question."
    srcs = [(int(i), b.strip()) for i, b in srcs]
    stopwords = STOPWORDS
    scored = []
    for idx, body in srcs:
        sents = _sentences(body)
        best, best_score = None, 0.0
        q_tokens = set(question.split())
        for sent in sents:
            st = {_stem(w) for w in _norm(sent).split()}
            content = [i for i in map(_stem, q_tokens) if i not in stopwords] or list(map(_stem, q_tokens))
            overlap = len(set(content) & st)
            score = overlap / (len(content) or 1)
            if score > best_score:
                best, best_score = sent, score
        scored.append((int(idx), body, best, best_score))
    scored.sort(key=lambda t: -t[3])
    top = scored[0]
    if question and top[3] < 0.3:
        return (
            "ANSWER_INSUFFICIENT_EVIDENCE: The available excerpts do not contain "
            f"enough information to answer \"{q_match.group(1) if q_match else ''}\"."
        )
    idx, body, best, _ = top
    quote = best or _sentences(body)[0]
    return f"{quote} [src:{idx}]"
