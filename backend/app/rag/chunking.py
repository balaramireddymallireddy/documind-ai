"""Chunking with overlap and source metadata preservation."""
import re

import numpy as np

from app.core.config import get_settings


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0
    return float(np.dot(va, vb) / denom)


def chunk_pages(pages: list[dict], chunk_size: int | None = None, overlap: int | None = None) -> list[dict]:
    """pages: [{text, page_number|None, section}] -> chunks [{text, page_number, section, chunk_index}].

    Keeps pages intact when a page fits the budget; otherwise splits within a
    page with character overlap. Never merges across page boundaries so page
    metadata stays truthful.
    """
    s = get_settings()
    chunk_size = chunk_size or s.chunk_size
    overlap = overlap or s.chunk_overlap
    chunks: list[dict] = []
    for page in pages:
        text = re.sub(r"[ \t]+", " ", page.get("text") or "").strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        if not text:
            continue
        section = (page.get("section") or "")[:200]
        pg = page.get("page_number")
        if len(text) <= chunk_size:
            chunks.append({"text": text, "page_number": pg, "section": section})
            continue
        step = max(chunk_size - overlap, 1)
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if len(piece) < overlap and chunks and chunks[-1]["page_number"] == pg:
                chunks[-1]["text"] = (chunks[-1]["text"] + " " + piece).strip()
                continue
            if not piece:
                continue
            chunks.append({"text": piece, "page_number": pg, "section": section})
        # deduplicate the tail overlap if the loop walked past the end once
    for i, c in enumerate(chunks):
        c["chunk_index"] = i
        c["token_estimate"] = max(len(c["text"]) // 4, 1)
    return chunks


def deduplicate_chunks(cands: list[dict], threshold: float = 0.9) -> list[dict]:
    """Drop near-identical retrieved chunks (overlaps during retrieval)."""
    kept = []
    for c in sorted(cands, key=lambda x: x["similarity"], reverse=True):
        dup = False
        for k in kept:
            if k["page_number"] == c["page_number"] and k["section"] == c["section"]:
                if c["text"][:200] in k["text"] or k["text"][:200] in c["text"]:
                    dup = True
                    break
        if not dup:
            kept.append(c)
    return kept


def rrf_fuse(rank01: list[str], rank02: list[str], k: int | None = None) -> list[str]:
    """Reciprocal Rank Fusion of two ranked id lists."""
    from app.core.config import get_settings as _gs
    k = k or _gs().rrf_k
    scores: dict[str, float] = {}
    for rank, ids in enumerate([rank01, rank02]):
        for pos, cid in enumerate(ids):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos + 1)
    return sorted(scores, key=lambda cid: -scores[cid])
