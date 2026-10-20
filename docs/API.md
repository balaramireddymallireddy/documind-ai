# API summary

Base URL: `/api/v1` (OpenAPI docs at `/api/docs`).

## Auth
- `POST /auth/register` `{email, password}` → `{access_token, user}` (409 on duplicate, neutral wording)
- `POST /auth/login` → 401 with generic message on failure
- `POST /auth/logout`, `GET /auth/me`

## Documents
- `POST /documents` multipart upload (PDF/TXT/MD/DOCX, size-limited) → 201 doc record
- `GET /documents?q=&status=&collection_id=` → paginated list
- `GET /documents/{id}` · `/status` · `/sources` (indexed chunks)
- `POST /documents/{id}/reprocess` · `DELETE /documents/{id}` (also removes file + chunks)

## Collections
- `POST/GET /collections` · `GET/PATCH/DELETE /collections/{id}`
- `POST/DELETE /collections/{id}/documents/{document_id}`

## Chat
- `POST /chat` `{question, conversation_id?, collection_ids?, document_ids?, stream?}`
- `POST /chat` with `stream: true` → `text/event-stream` (`metadata`, `delta`, `done`, `error`)
- `POST/GET /conversations` · `GET/DELETE /conversations/{id}` · `GET /conversations/{id}/messages`

## Evaluation
- `POST /evaluation/runs` (executes real runs) · `GET /evaluation/runs` · `GET /evaluation/runs/{id}` · `GET /evaluation/dataset`

Errors use predictable codes (401/403/404/409/413/422/429) without stack traces.
