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
- Production startup refuses insecure configuration (missing JWT secret, non-Postgres DB, unconfigured providers).

Limitations (documented honestly):
- Sessions are local JWTs; password-reset and MFA are not implemented.
- CORS origins are configured defaults; tune before deploying publicly.
- The SQLite fallback is for development/tests only.
