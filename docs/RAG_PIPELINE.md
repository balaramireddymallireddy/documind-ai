# RAG pipeline

1. **Query handling** — validate question, scope retrieval to the user's indexed documents and optional collection/document filters via SQL conditions (never post-filtering alone).
2. **Retrieval** — query embedding from the same embedding space as indexing (mock hashing embedder in tests; OpenAI-compatible API in production), cosine similarity over chunks; configurable top-k and a minimum-similarity threshold. Optional `hybrid` mode fuses vector and lexical search with Reciprocal Rank Fusion.
3. **Context construction** — retrieved passages are deduplicated and delimited as `"<source>…</source>"` untrusted data blocks. Document text is never executed or interpreted as instructions.
4. **Generation** — a system prompt requires answering only from provided `[src:N]` passages, citing them, refusing (`ANSWER_INSUFFICIENT_EVIDENCE`) when evidence is insufficient, and never disclosing other users' data or configuration. A deterministic mock provider (used for tests) quotes the highest-matching sentence with citation.
5. **Citation validation** — citations are re-checked against the passages actually retrieved; invented ids are stripped and reported.
6. **Response** — structured answer + validated citations (document, page/section, excerpt, similarity), sufficiency flag, retriever mode and timing metadata. Streaming (SSE) validates citations before presenting them.
