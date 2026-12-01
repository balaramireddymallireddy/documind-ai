# DocuMind AI

A production-quality **Retrieval-Augmented Generation (RAG) document question-answering platform**. Upload documents, ask questions, and get answers grounded in retrieved passages with citations you can click and inspect — and honest "insufficient evidence" responses when the documents don't contain the answer.

## Features

- **Document ingestion** — PDF, TXT, Markdown, DOCX; chunking with page/section metadata; background processing with statuses (uploaded → processing → indexed / failed) and retry; idempotent reprocessing.
- **Grounded RAG pipeline** — cosine retrieval with per-user ownership enforced in SQL; pgvector SQL ranking (vector column + HNSW cosine index) on PostgreSQL, with a controlled, logged fallback to JSON embeddings scored in-process on SQLite or when the extension is unavailable. Hybrid lexical+vector retrieval by default (Reciprocal Rank Fusion); configurable top-k and minimum similarity.
- **Citations and anti-hallucination** — every answer is generated only from retrieved passages, citations are validated against actually-retrieved chunks, and unanswerable questions are refused. Retrieved text is treated as untrusted data and never executed.
- **Embedding and LLM providers** — any OpenAI-compatible API, a local open-source embedding model (`sentence-transformers/all-MiniLM-L6-v2`, lazy-loaded, optional dependency), plus deterministic mock providers for tests. Every vector is stamped with its vector-space identity (`provider:model:dimensions`, plus the canonical endpoint for OpenAI-compatible APIs); retrieval never compares incompatible vector spaces, and an un-reindexed corpus produces an explicit re-index message rather than a silent empty answer. Unconfigured providers are reported honestly, never faked.
- **Evaluation framework** — authored dataset (answerable + unanswerable cases) measured by real runs: document-level Recall@k, expected-fact hit rate, unanswerable refusal rate, citation validity, latency. JSON + Markdown reports.
- **Security** — bcrypt password hashing, JWT sessions, rate-limited auth/upload/chat, ownership checks on every private endpoint, adversarial prompt-injection tests, safe error handling, secrets only via environment.
- **Full UI** — landing page, dashboard (live backend stats), documents upload/management, chat with clickable citations, streaming answers (SSE), evaluation run viewer, settings. Responsive and keyboard-accessible.

## Stack

Python 3.10+ · FastAPI · SQLAlchemy 2 · Alembic · PostgreSQL + pgvector (JSON fallback) · Pydantic · PyJWT · passlib/bcrypt · pytest · pypdf · python-docx · React 18 · TypeScript · Vite · Tailwind CSS · TanStack Query · React Router · Lucide · Docker Compose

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
│   │   └── tests/         # pytest suite (246 tests)
│   ├── alembic/           # migrations
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/              # React + TS + Vite + Tailwind
├── docs/                  # ARCHITECTURE, RAG_PIPELINE, API, SECURITY, EVALUATION, DEPLOYMENT, REINDEX_RUNBOOK, PROJECT_AUDIT
├── scripts/run_evaluation.py
├── scripts/reindex_embeddings.py   # operator CLI: plan/apply a corpus re-index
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

The compose file runs PostgreSQL (pgvector image) health-gated before the backend starts; migrations run automatically at container start. The chain includes `0003_chunk_similarity`, which repairs databases created by the original schema (`similarity_monitor` → ORM's `similarity`) and backfills NULL chunk metadata; it aborts with a clear error if orphan chunk rows need manual attention.

## Public routes and branding

Public: `/` (landing), `/login`, `/register`, any unknown route (404 page).
Authenticated: `/app`, `/app/documents`, `/app/chat`, `/app/evaluation`, `/app/settings`.
The DocuMind logo appears on the landing page, auth screens and app shell; clicking it returns to `/`.
Brand assets: `frontend/public/favicon.svg`, `documind-mark.svg`, `apple-touch-icon.png`, `icon-192.png`, `icon-512.png` (wired in `frontend/index.html`).

## Running tests and evaluation

```bash
cd backend
pytest app/tests          # 246 tests incl. ownership, ingestion, RAG grounding, pgvector parity, migrations, security
cd ..
python scripts/run_evaluation.py --out reports
```

The evaluation CLI lives at the repository root and writes to `reports/` there.
Executed results (mock embedding + mock answerer, hybrid retrieval, 2026-10-20):

| Metric                  | Value |
|-------------------------|-------|
| Retrieval Recall@k (doc)| 1.00  |
| Expected-fact hit rate  | 1.00  |
| Citation validity       | 1.00  |
| Unanswerable refusal    | 1.00  |
| Avg latency             | 0 ms (mock, in-process) |

See `docs/EVALUATION.md` for conditions and honest limitations (small dataset; no chunk-level labels; metrics describe the configured providers only).

### Real embeddings vs mock (stress-v1, 24 cases)

MiniLM-L6-v2 weights were actually downloaded and loaded in the sandbox venv. Hybrid retrieval
improves rank-1 quality at ~5–7 ms per retrieval and ~472 MB RSS (vs ~1–2 ms and 84 MB for the
hash mock); chunk R@6 and every behaviour metric stayed at 1.0:

| Embedder | Chunk R@1 | Chunk R@3 | Chunk R@6 | MRR | Top-1 relevant |
|---|---|---|---|---|---|
| mock hash, 256d | 0.5870 | 1.0000 | 1.0000 | 0.8261 | 0.6522 |
| MiniLM-L6-v2, 384d | 0.7609 | 0.9783 | 1.0000 | 0.9058 | 0.8261 |

Full tables (including the 25-chunk distractor corpus), per-case regressions and setup are in
`docs/EVALUATION.md`. The default provider is unchanged.

### Activating a new embedding model

Changing the embedding provider/model/dimensions moves the application into a different
vector space, so the stored corpus has to be re-indexed before it is searchable again.
Nothing happens automatically: `GET /api/ready` reports the active vector space (a safe
provider/model/width label plus a fingerprint, never the raw signature) and how many
documents need a re-index. A single stale document can be repaired from the Documents
page or with `POST /api/v1/documents/{id}/reindex` (202 + job id, one active job per
document); a whole corpus is migrated by an operator:

```bash
python scripts/reindex_embeddings.py                                    # dry run: what would change
python scripts/reindex_embeddings.py --check-provider                   # the model must load
python scripts/reindex_embeddings.py --apply --signature "<signature>" --batch-size 10
```

Document ids, owners, files, metadata, conversations and permissions are never touched —
only the vectors. A failed document keeps its previous index, and a retry cannot create
duplicate chunks. The full procedure, including rollback, is in
[`docs/REINDEX_RUNBOOK.md`](docs/REINDEX_RUNBOOK.md).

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
- SQLite fallback is not for production; PostgreSQL is the supported database in deployment. With pgvector the vectors are mirrored into a `vector(N)` column and ranked in SQL (HNSW cosine index); without it, retrieval still works from JSON embeddings scored in Python. In a measured 20,000-chunk corpus (256 dimensions), vector-only retrieval was ~21.7 ms median with pgvector vs ~1192 ms with the JSON path (identical top-6, single machine, local socket).
- `pgvector` is required for SQL vector ranking; a plain PostgreSQL without the extension falls back to JSON automatically. Changing embedding dimensions requires a migration and a re-index (the column is sized `vector(EMBEDDING_DIMENSIONS)`).
- Embedding calls are made one text at a time (no batching), and provider/OpenCode calls have a timeout but no automatic retry/backoff. Failures fall back or surface as a failed document/answer.
- PDF extraction has a failure-path test (blank/scanned PDF) but no automated success-path test for a text PDF; PDF text extraction itself relies on pypdf.
- DOCX "pages" are synthetic ~3500-character groups, not the document's real page breaks.
- Duplicate uploads are accepted as separate documents (no content-hash dedupe in the upload endpoint).
- Password reset, MFA, refresh tokens, and server-side session revocation are not implemented (noted in `docs/SECURITY.md`).
- Reranker is an interface stub; it is not applied during retrieval.
- The Docker Compose stack is prepared but not executed in this environment (no Docker daemon); steps are documented in `docs/DEPLOYMENT.md`.
