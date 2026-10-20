# DocuMind AI

A production-quality **Retrieval-Augmented Generation (RAG) document question-answering platform**. Upload documents, ask questions, and get answers grounded in retrieved passages with citations you can click and inspect — and honest "insufficient evidence" responses when the documents don't contain the answer.

## Features

- **Document ingestion** — PDF, TXT, Markdown, DOCX; chunking with page/section metadata; background processing with statuses (uploaded → processing → indexed / failed) and retry; idempotent reprocessing.
- **Grounded RAG pipeline** — vector retrieval (pgvector in production) with per-user ownership enforced in SQL; optional hybrid retrieval (Reciprocal Rank Fusion); configurable top-k and minimum similarity.
- **Citations and anti-hallucination** — every answer is generated only from retrieved passages, citations are validated against actually-retrieved chunks, and unanswerable questions are refused. Retrieved text is treated as untrusted data and never executed.
- **Multi-provider LLM layer** — any OpenAI-compatible API for chat and embeddings, plus a deterministic mock provider for tests. Unconfigured providers are reported honestly, never faked.
- **Evaluation framework** — authored dataset (answerable + unanswerable cases) measured by real runs: document-level Recall@k, expected-fact hit rate, unanswerable refusal rate, citation validity, latency. JSON + Markdown reports.
- **Security** — bcrypt password hashing, JWT sessions, rate-limited auth/upload/chat, ownership checks on every private endpoint, adversarial prompt-injection tests, safe error handling, secrets only via environment.
- **Full UI** — landing page, dashboard (live backend stats), documents upload/management, chat with clickable citations, streaming answers (SSE), evaluation run viewer, settings. Responsive and keyboard-accessible.

## Stack

Python 3.10+ · FastAPI · SQLAlchemy 2 · Alembic · PostgreSQL + pgvector (SQLite for dev/tests) · Pydantic · PyJWT · passlib/bcrypt · pytest · pypdf · python-docx · React 18 · TypeScript · Vite · Tailwind CSS · TanStack Query · React Router · Lucide · Docker Compose

## Repository layout

```
documind-ai/
├── backend/
│   ├── app/
│   │   ├── api/v1/        # REST routes
│   │   ├── core/          # settings, logging
│   │   ├── db/            # engine/session
│   │   ├── models/        # SQLAlchemy models
│   │   ├── schemas/       # request/response validation
│   │   ├── security/      # hashing, JWT, rate limits
│   │   ├── ingestion/     # parsers, chunking, background pipeline
│   │   ├── rag/           # providers, retrieval, generation, validation
│   │   ├── evaluation/    # dataset + metrics + reports
│   │   └── tests/         # pytest suite (28 tests)
│   ├── alembic/           # migrations
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/              # React + TS + Vite + Tailwind
├── docs/                  # ARCHITECTURE, RAG_PIPELINE, API, SECURITY, EVALUATION, DEPLOYMENT
├── scripts/run_evaluation.py
├── reports/               # generated evaluation reports
├── docker-compose.yml
├── .env.example
└── README.md
```

## Quick start (local development)

```bash
# backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# SQLite by default; run tests
pytest app/tests
# run the API
uvicorn app.main:app --reload   # http://localhost:8000  (docs at /api/docs)

# frontend
cd ../frontend
npm install
npm run dev                     # http://localhost:5173 (proxies /api to :8000)
```

Environment variables are documented in `.env.example`. Never commit `.env`.

## Docker deployment

```bash
cp .env.example .env   # set JWT_SECRET, POSTGRES_PASSWORD, provider keys
docker compose up -d --build
# then open http://localhost:8080 ; API health at http://localhost:8000/api/health
```

The compose file runs PostgreSQL (pgvector image) health-gated before the backend starts; migrations run automatically at container start.

## Public routes and branding

Public: `/` (landing), `/login`, `/register`, any unknown route (404 page).
Authenticated: `/app`, `/app/documents`, `/app/chat`, `/app/evaluation`, `/app/settings`.
The DocuMind logo appears on the landing page, auth screens and app shell; clicking it returns to `/`.
Brand assets: `frontend/public/favicon.svg`, `documind-mark.svg`, `apple-touch-icon.png`, `icon-192.png`, `icon-512.png` (wired in `frontend/index.html`).

## Running tests and evaluation

```bash
cd backend
pytest app/tests          # 28 tests incl. ownership, ingestion, RAG grounding, security
python scripts/run_evaluation.py --out ../reports
```

Executed results (mock embedding + mock answerer, vector retrieval, 2026-10-19):

| Metric                  | Value |
|-------------------------|-------|
| Retrieval Recall@k (doc)| 1.00  |
| Expected-fact hit rate  | 1.00  |
| Citation validity       | 1.00  |
| Unanswerable refusal    | 1.00  |
| Avg latency             | ≈4 ms |

See `docs/EVALUATION.md` for conditions and honest limitations (small dataset; no chunk-level labels; metrics describe the configured providers only).

## OpenCode integration (optional AI generation)

DocuMind can use a **locally running OpenCode headless server**
(`opencode serve --port 3000`) for grounded answer generation while keeping
the deterministic extractive answer path as an automatic fallback.

**Configure** (placeholders only, never commit real secrets):
```env
LLM_PROVIDER=opencode              # mock (default) | openai_compatible | opencode
OPENCODE_BASE_URL=http://127.0.0.1:3000
OPENCODE_ALLOWED_MODELS=           # optional allow-list of model ids
OPENCODE_DEFAULT_MODEL=            # optional preferred model id
OPENCODE_AGENT=build
```
OpenCode keeps provider credentials in its own storage (`~/.local/share/opencode/auth.json`);
this app never reads or proxies them, and the browser never talks to OpenCode directly —
the frontend only sees the backend's sanitized catalogue endpoint
`GET /api/v1/models` (model id, name, provider id, pricing classification).

**Model selection.** The chat header has a compact selector:

- **Automatic** — uses a verified-free model from the live catalogue, never a
  paid or unknown-price model; if OpenCode is unreachable, answers fall back
  to deterministic extraction.
- **OpenCode models** — all models offered by the installed server, labelled
  `free` / `paid` / `unknown price` strictly from catalogue cost metadata
  (a zero-cost id without a free designation stays "unknown price").
- **Deterministic mode (no AI)** — no generation request is sent to OpenCode.

The preference is stored in `localStorage` (`documind.model_pref`) and is
kept in sync with the catalogue: a model id that disappears is reset to
Automatic on the next load. Switching models never loses conversation
history, document selection or chat state.

**Fallback (automatic, bounded).** When OpenCode is down, the session or the
model is gone, requests time out or are rate-limited, an answer is malformed,
or an AI answer cites no valid retrieved source, the existing deterministic
extractive generator answers from the same retrieved evidence. Mode is shown
per answer (`ai`, `deterministic`, `fallback`) with a concise notice; a
fallback is never displayed as AI-generated. Retrieval, citations and
source permissions are unchanged.

**Testing without exposing OpenCode:** tests (`app/tests/test_opencode_integration.py`,
frontend `ModelSelector.test.tsx`) use a fake client and bundled catalogue —
no network, no real provider key. To point a local dev instance at a real
OpenCode server, bind it to 127.0.0.1 only; do not enable its public tunnel.

## Known limitations

- Python 3.10/3.12-compatible (project targeted a currently supported release; CI should pin a base image).
- The OpenCode upstream at the free tier intermittently rejects generation requests
  with HTTP 403 ("free tier can only be used from within OpenCode") even for valid,
  correctly-authenticated sessions — verified live once; such failures fall back
  to deterministic extraction automatically.
- Chunk-level MRR is 0 because the dataset indexes documents, not individual chunks, as ground truth.
- SQLite fallback is not for production; PostgreSQL + pgvector is the supported database in deployment.
- Password reset, MFA, and refresh tokens are not implemented (noted in `docs/SECURITY.md`).
- Reranker is an interface stub; enable by configuring `RERANK_PROVIDER`.
- The Docker Compose stack is prepared but not executed in this environment (no Docker daemon); steps are documented in `docs/DEPLOYMENT.md`.
