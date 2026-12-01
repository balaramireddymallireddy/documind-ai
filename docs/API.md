# API summary

Base URL: `/api/v1` (OpenAPI docs at `/api/docs`).

## Auth
- `POST /auth/register` `{email, password}` → `{access_token, user}` (409 on duplicate, neutral wording)
- `POST /auth/login` → 401 with generic message on failure
- `POST /auth/logout`, `GET /auth/me`

## Documents
- `POST /documents` multipart upload (PDF/TXT/MD/DOCX, size-limited) → 201 doc record
- `GET /documents?q=&status=&index_state=&collection_id=` → paginated list
  (`index_state` filter: `current`, `stale`, `missing`, `reindexing`)
- `GET /documents/{id}` · `/status` · `/sources` (indexed chunks)
  Every document record carries `index_state` (`current`, `stale`, `pending`,
  `queued`, `processing`, `reindexing`, `missing`, `failed`) and an `embedding`
  health object:
  ```json
  {"state": "stale", "compatible": false, "ready_for_retrieval": false,
   "reason": "Indexed with mock / mock-embed-1 (256 dims), but the active embedder is …",
   "recommended_action": "reindex",
   "active": {"provider": "sentence_transformers", "model": "…", "dimensions": 384,
              "label": "sentence_transformers / … (384 dims)", "fingerprint": "b1e6f4c9a2d3",
              "endpoint_fingerprint": ""},
   "stored": {"provider": "mock", "model": "mock-embed-1", "dimensions": 256,
              "label": "mock / mock-embed-1 (256 dims)", "fingerprint": "0a1b2c3d4e5f",
              "endpoint_fingerprint": ""},
   "job": {"id": "…", "status": "failed", "attempt": 2, "error": "…", "duration_ms": 12,
           "created_at": "…"}}
  ```
  `recommended_action` is `none` | `wait` | `reindex` | `reprocess`. The raw
  signature is **never** returned: for `openai_compatible` it contains the gateway
  URL, so the API sends a safe `label` plus opaque fingerprints instead.
- `GET /documents/{id}/embedding-health` → the health object above, including the
  latest ingestion job (queued/running/done/failed and its error).
- `POST /documents/{id}/reindex` → **202** `{document_id, job_id, job_status,
  embedding}`. Queues a rebuild into the active vector space on the existing
  worker; 409 when an ingestion/re-index is already queued or running, 400 when the
  document has no usable index (reprocess it instead). Ownership is enforced: a
  foreign id is a 404.
- `POST /documents/{id}/reprocess` (re-ingest from the original file) ·
  `DELETE /documents/{id}` (also removes file + chunks)

## Collections
- `POST/GET /collections` · `GET/PATCH/DELETE /collections/{id}`
- `POST/DELETE /collections/{id}/documents/{document_id}`

## Chat
- `POST /chat` `{question, conversation_id?, collection_ids?, document_ids?, stream?, model?}`
- `POST /chat` with `stream: true` → `text/event-stream` (`metadata`, `notice`, `delta`, `done`, `error`); `done` carries the persisted assistant `message_id`
- `POST/GET /conversations` · `GET/DELETE /conversations/{id}` · `GET /conversations/{id}/messages`

## Models
- `GET /models` → sanitized OpenCode catalogue (`models`, `free_models`, `available`, `error`); no provider credentials

## Embeddings
- `GET /embeddings/status` → the caller's own corpus: `identity` (provider, model,
  dimensions, safe `label`, `fingerprint`, whether the model is usable locally),
  `corpus` (documents per index state, including `documents_missing`), `ready` and
  `reasons`, plus `stale_documents` (`stored_label` / `stored_fingerprint`, never the
  raw signature). Counts and labels only — no file names, no content, no endpoints,
  no credentials.

## Health
- `GET /api/health` → liveness `{status, service, version}`
- `GET /api/ready` → `{status, database, providers, embeddings}`; HTTP 503 when the
  database is unavailable. `embeddings` reports the active provider/model/dimensions,
  a safe `label` and `fingerprint` (no raw signature, since the probe is
  unauthenticated), whether the configured model can be used, and how many documents
  are stale (`documents_needing_reindex`) or have no vectors (`documents_missing`).

## Evaluation
- `POST /evaluation/runs` (executes real runs) · `GET /evaluation/runs` · `GET /evaluation/runs/{id}` · `GET /evaluation/dataset`

Errors use predictable codes (401/403/404/409/413/422/429) without stack traces.
