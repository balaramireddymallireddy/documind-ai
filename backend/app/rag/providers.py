"""Provider interfaces: embeddings, LLM, rerank.

- "mock": deterministic, dependency-free providers used for tests/dev.
- "openai_compatible": any OpenAI-style chat/embeddings API (OpenAI, vLLM,
  Ollama with /v1, etc.), configured via LLM_BASE_URL / LLM_API_KEY.
"""
import hashlib
import json
import re
import urllib.request
from typing import Callable

import numpy as np

from app.core.config import get_settings


class ProviderError(RuntimeError):
    pass


# ---------------------------------------------------------------- embeddings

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
    if provider == "mock":
        return [_mock_embedding(t) for t in texts]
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
                except Exception:
                    piece = ""
                if piece:
                    stream_cb(piece)
    except Exception as e:
        raise ProviderError(f"Provider stream failed: {type(e).__name__}") from e


# ------------------------------------------------------------- mock LLM

def _sentences(text: str) -> list[str]:
    return [m.strip() for m in re.split(r"(?<=[.!?])\s+", text.strip()) if m.strip()]


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _mock_answer(user_content: str) -> str:
    """Deterministic grounded answer. Also serves as the automatic fallback
    answer generator for real providers (same retrieval context, zero
    external dependencies)."""
    srcs = re.findall(r"\[src:(\d+)\].*?<source>(.*?)</source>", user_content, re.S)
    q_match = re.search(r"^Question:\s*(.+)$", user_content, re.M)
    question = _norm(q_match.group(1)) if q_match else ""
    if not srcs:
        return "ANSWER_INSUFFICIENT_EVIDENCE: No passages were retrieved for this question."
    srcs = [(int(i), b.strip()) for i, b in srcs]
    stopwords = {
        "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in",
        "on", "for", "and", "or", "do", "does", "did", "what", "which", "how",
        "when", "who", "whom", "s", "t", "it", "its", "this", "that",
    }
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
