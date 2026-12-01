# Security notes

Implemented and tested (app/tests/):
- bcrypt password hashing; stateless JWT sessions with expiry.
- Generic login/registration failures (no account-existence disclosure); duplicate registration yields neutral 409.
- Ownership enforced in SQL for every document, chunk retrieval, collection and conversation endpoint; cross-user access tests (documents, sources, chat, conversations).
- Rate limiting on auth, uploads and chat endpoints.
- Upload validation: extension + magic-byte + content checks (not trusting MIME alone), size caps, safe server-side filenames (generated UUIDs) in a private docstore.
- Parameterised ORM queries everywhere (no string-built SQL).
- Retrieved passages treated as untrusted data; system prompt forbids following document instructions; adversarial-document tests verify no prompt override or cross-user leakage.
- Error handlers never leak stack traces; credential-like strings are redacted from logs.
- Production startup refuses insecure configuration (placeholder/short JWT secret, non-Postgres DB, mock providers, auth bypass, unknown providers, and openai_compatible providers without base URL/API key). This is enforced at import time, so the process exits before serving traffic.
- `/api/ready` returns 503 when the database is unreachable, so orchestrator health checks fail closed.
- Upload bodies are read with a hard cap; nginx also caps request bodies at 30 MB.

Limitations (documented honestly):
- Sessions are local JWTs. Logout only clears the client token; there is no server-side revocation, so a stolen token stays valid until expiry (default 24 h). Password-reset and MFA are not implemented.
- Rate limits are in-process per worker and keyed by client IP; multiple workers or a misconfigured proxy weaken them.
- CORS origins are configured defaults; set explicit production origins.
- The SQLite fallback is for development/tests only.
- `AUTH_BYPASS_ENABLED` is refused in production, but a non-production deployment exposed publicly with it enabled would accept synthetic sessions; never enable it outside local testing.
- DOCX uploads are extension/magic-checked only loosely and parsers run in-process without a resource budget; a crafted archive can consume CPU/memory up to the upload cap. OCR for scanned PDFs is not supported.
- OpenCode server basic auth (`OPENCODE_SERVER_PASSWORD`) is not supported by the client; keep the server bound to loopback and unauthenticated, or add client auth before exposing it.
