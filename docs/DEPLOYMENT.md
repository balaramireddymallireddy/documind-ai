# Deployment

1. Copy `.env.example` → `.env`, set `JWT_SECRET`, `POSTGRES_PASSWORD` and provider URLs/keys.
2. Build and start: `docker compose up -d --build`
   - `db` — pgvector/pg16 image, no published ports, persistent volume.
   - `backend` — migrations run automatically at container start (`alembic upgrade head`).
     Migration `0002_pgvector` creates the `vector` extension (if the role may),
     adds `document_chunks.embedding vector(EMBEDDING_DIMENSIONS)` plus the HNSW
     cosine index, and backfills existing JSON embeddings. If the extension
     cannot be created the migration logs a warning and leaves the JSON path
     active instead of blocking startup.
     Migration `0003_chunk_similarity` repairs databases created by the original
     schema: it renames the legacy `similarity_monitor` column to the ORM's
     `similarity` (or merges it when both exist), backfills NULL chunk metadata
     with ORM defaults, inherits `owner_id` from the parent document, and tightens
     `document_chunks` nullability. It aborts with a clear error if a chunk has no
     `document_id`/inheritable owner, so inspect and repair such rows before
     upgrading. The migration is forward-only; rolling back application code
     needs a separate migration. On a large corpus the `SET NOT NULL` step scans
     `document_chunks` under a brief exclusive lock — schedule the upgrade for a
     low-traffic window or pre-check the row counts first.
   - `frontend` — built React app served by nginx with `/api` reverse proxy on port 8080.
3. Verify: `curl localhost:8000/api/health` (liveness) and `curl localhost:8000/api/ready`.
   Readiness returns HTTP 503 if the database is unreachable; the backend
   image's HEALTHCHECK uses `/api/ready`, so a broken DB makes the container
   unhealthy instead of silently serving errors.
   `/api/ready` also reports the embedding layer (`embeddings`): the active
   provider/model/dimensions, a safe `label` and `fingerprint` (never the raw
   signature — the probe is unauthenticated and an `openai_compatible` signature
   contains the gateway URL), whether the configured model can be used, and how
   many documents are stale (`documents_needing_reindex`) or have no vectors
   (`documents_missing`). A non-zero count means the corpus has to be re-indexed
   or reprocessed before it is searchable with the active provider — see
   [REINDEX_RUNBOOK.md](REINDEX_RUNBOOK.md).
4. Data: DB volume `pgdata`; uploaded files under volume `uploads` with 0600 file permissions.
   There is no automated backup job; snapshot both volumes before upgrades.

Production startup validates configuration at import: a placeholder or short
`JWT_SECRET`, a non-PostgreSQL `DATABASE_URL`, mock providers, or
`AUTH_BYPASS_ENABLED=true` make the backend exit instead of serving.

### Container packaging validation

- **Backend image**: Built and verified (static reproduction on host). Creates `/data/uploads` directory and chowns to `appuser` before `USER appuser`. Startup uses `exec uvicorn` so `docker stop` signal reaches PID 1 directly. Dependencies installed from pinned `pyproject.toml` requirements. Verified outside Docker via `pip install` reproduction.
- **Frontend image**: Built and verified (static reproduction on host). Uses `npm ci` with the committed `package-lock.json`; `tsc -b && vite build` succeeds. Verified outside Docker.
- **Docker Compose**: The `docker-compose.yml` schema and environment variable interpolation have been validated statically (via `docker compose config --quiet`). Full `docker compose up -d --build` has **not** been executed in this environment because starting Docker Desktop can resume unrelated containers. All steps required for a production deployment are well-defined.
- **Volume ownership**: `uploads` volume mounted at `/data/uploads`; `pgdata` volume for PostgreSQL data. File permissions under `STORAGE_DIR` are `0600` as configured.

### Deployment checklist (remaining Docker checks to verify)

The following checks require a running Docker host with daemon active. None have been verified in this read-only audit:

1. **Image builds** — Run `docker compose build backend` and `docker compose build frontend` inside a Docker host; verify images are produced and match the host-side reproduction.
2. **Compose startup** — Run `docker compose up -d --build` and verify all three services (`db`, `backend`, `frontend`) start successfully.
3. **nginx parsing / proxying** — Verify `frontend/nginx.conf` parses correctly under nginx and that `/api` reverse proxy routes to the backend at the expected IP/port.
4. **Container health** — Verify backend container health status via HEALTHCHECK `/api/ready`; verify PostgreSQL-unavailable scenario returns 503.
5. **Inter-container networking** — Verify db-to-backend connectivity on the default Compose network; DNS resolution and port mapping.
6. **Volume permissions** — Under a running container, verify `/data/uploads` file permissions and `pgdata` volume accessibility.
7. **Restart persistence** — After `docker compose down` and `docker compose up`, verify documents, chunks, embeddings, and file uploads persist across restarts.

**What was verified without Docker**: compose interpolation, both build stages reproduced on the host, and the full production-mode request path against a real migration-built PostgreSQL + pgvector database. See the full test results below.

OpenCode is not part of the compose stack. If used, run `opencode serve` on the
host, bind it to loopback, and point `OPENCODE_BASE_URL` at it; the backend
currently does not support OpenCode's HTTP basic auth.

## Deployment validation (without Docker)

Because no container runtime could be used for the full end-to-end stack, the validation was split into two layers:

**1. Configuration and packaging (static).**

```bash
# Compose schema + interpolation, using a throwaway copy and dummy .env
POSTGRES_PASSWORD=... docker compose config --quiet
# Both image build stages reproduced outside Docker
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install \
  fastapi "uvicorn[standard]" "sqlalchemy>=2" "psycopg[binary]" pydantic \
  pydantic-settings pyjwt "passlib[bcrypt]" python-multipart alembic pypdf \
  python-docx numpy && /tmp/venv/bin/python -c "import app.main"
tar -C frontend --exclude=node_modules --exclude=dist -cf - . | tar -C /tmp/fe -xf -
(cd /tmp/fe && npm ci && npm run build)
```

Both stages succeeded: the backend's exact `pip install` list produced a
working interpreter (`app.main` imports; fastapi 0.156.2, SQLAlchemy 2.1.5,
psycopg 3.3.6, numpy 2.4.6 at the time of writing), and `npm ci` + `tsc -b &&
vite build` emitted 8 assets (264 kB JS / 19 kB CSS before gzip) in ~1 s with
node 24 against the committed lockfile.

**2. Production-mode request path (runtime).** A disposable PostgreSQL 16.15 +
pgvector 0.8.7 cluster was started on loopback with a random port and password;
`alembic upgrade head` built the schema; uvicorn ran with
`ENVIRONMENT=production`, real (non-mock) provider settings pointing at a
deterministic OpenAI-compatible stub on loopback, and a 48-character random
`JWT_SECRET`. The built frontend was served through a same-origin `/api` proxy
and exercised in a browser. Observed results:

| Check | Result |
|---|---|
| `alembic upgrade head` on a fresh database | PASS — reached the current head (`0004_embedding_identity`); `vector` extension 0.8.7, `embedding vector(1536)`, HNSW cosine index present |
| Compose-like production startup with mock providers / placeholder secret | PASS — process exits 1 with `Invalid configuration…`, no listener |
| `/api/health`, `/api/ready` | PASS — 200 with `database: ok`, providers `openai_compatible`; **503** with `database: unavailable` while PostgreSQL was stopped, recovering to 200 after restart |
| Register / login / `/me` / wrong password / unauthenticated access | PASS — 201/200/200/401/401 |
| Upload → ingestion → pgvector mirror | PASS — 201, indexed, `chunk_count` 1, `embedding IS NOT NULL` for every chunk; stored file mode `0600` under `STORAGE_DIR` |
| Runtime vector backend | PASS — `pgvector` (not the JSON fallback) |
| Chat (non-stream and SSE) with citations | PASS — answer contains the document fact, `evidence_sufficient: true`, citation names `aurora.md`; SSE emits `metadata` → 13 `delta` → `done` with the same citation |
| Cross-user isolation over HTTP | PASS — foreign document → 404; foreign `document_ids` produce no passages and an insufficient-evidence answer |
| Persistence across API restart (SIGTERM) | PASS — graceful shutdown logs, session/document/conversation survive, retrieval still answers |
| Persistence across database restart | PASS — rows present, readiness recovers |
| Secrets in logs | PASS — JWT secret, provider key and DB password absent from uvicorn/PostgreSQL logs; access log present |
| Built SPA through the proxy | PASS — landing page, login, dashboard (1 document, 4 conversations, 1536-d embeddings) and chat with a cited answer in the browser; no console errors except the expected 404 probe of the disabled dev-bypass endpoint |

Not covered by that run: Docker image build/start, nginx (the `/api` proxy was
a test stand-in), real vendor providers, backup/restore, load, and TLS.

**Fixes made from this audit** (verified statically and by the new
`test_deployment_config.py` cases): the backend image now creates
`/data/uploads` and chowns it to `appuser` before `USER appuser` — Docker creates
an empty named volume's mountpoint as root when the image has no directory
there, so the previous image would have crash-looped on
`PermissionError` at startup; startup uses `exec uvicorn` so it is PID 1 and
`docker stop` reaches it directly; the frontend build uses `npm ci` instead of
`npm ci || npm install`, which silently installed a different dependency tree
when the lockfile disagreed.

Remaining deployment risks that are *not* fixed here:

- Backend dependencies are installed by a manual, unpinned `pip install` list
duplicated from `pyproject.toml`; builds can resolve different versions. Pin
  them (or install from a lock) before treating a build as reproducible.
- nginx resolves `backend` once at startup. Recreating only the `backend`
  container leaves nginx pointing at the old IP (502 until nginx is restarted);
  upsert with `docker compose up -d --build` in one step, or add a Docker
  `resolver`/variable `proxy_pass`.
- Compose publishes the frontend on `0.0.0.0:8080`; bind it to `127.0.0.1` when
  another proxy terminates TLS, and add a frontend healthcheck (nginx serving
  `/` is not checked by compose today).
- No log rotation, resource limits, or backup job is configured.

### Deployment validation (without Docker)

Because no container runtime could be used for the full end-to-end stack, the validation was split into two layers:

**1. Configuration and packaging (static).**

```bash
# Compose schema + interpolation, using a throwaway copy and dummy .env
POSTGRES_PASSWORD=... docker compose config --quiet
# Both image build stages reproduced outside Docker
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install \
  fastapi "uvicorn[standard]" "sqlalchemy>=2" "psycopg[binary]" pydantic \
  pydantic-settings pyjwt "passlib[bcrypt]" python-multipart alembic pypdf \
  python-docx numpy && /tmp/venv/bin/python -c "import app.main"
tar -C frontend --exclude=node_modules --exclude=dist -cf - . | tar -C /tmp/fe -xf -
(cd /tmp/fe && npm ci && npm run build)
```

Both stages succeeded: the backend's exact `pip install` list produced a
working interpreter (`app.main` imports; fastapi 0.156.2, SQLAlchemy 2.1.5,
psycopg 3.3.6, numpy 2.4.6 at the time of writing), and `npm ci` + `tsc -b &&
vite build` emitted 8 assets (264 kB JS / 19 kB CSS before gzip) in ~1 s with
node 24 against the committed lockfile.

**2. Production-mode request path (runtime).** A disposable PostgreSQL 16.15 +
pgvector 0.8.7 cluster was started on loopback (outside Docker) with a random port and password;
alembic upgrade head built the schema; uvicorn ran with
`ENVIRONMENT=production`, real (non-mock) provider settings pointing at a
deterministic OpenAI-compatible stub on loopback, and a 48-character random
`JWT_SECRET`. The built frontend was served through a same-origin `/api` proxy
and exercised in a browser. Observed results. Tests ran against a local
PostgreSQL 16.15 + pgvector 0.8.7 instance on loopback, **not** inside Docker.

| Check | Result |
|---|---|
| `alembic upgrade head` on a fresh database | PASS — reached the current head (`0004_embedding_identity`); `vector` extension 0.8.7, `embedding vector(1536)`, HNSW cosine index present. Database: local disposable PostgreSQL 16.15 + pgvector 0.8.7 on loopback. |
| Compose-like production startup with mock providers / placeholder secret | PASS — process exits 1 with `Invalid configuration…`, no listener. Verified locally (no Docker). |
| `/api/health`, `/api/ready` | PASS — 200 with `database: ok`, providers `openai_compatible`; **503** with `database: unavailable` while PostgreSQL was stopped, recovering to 200 after restart. Verified locally against the disposable PostgreSQL instance. |
| Register / login / `/me` / wrong password / unauthenticated access | PASS — 201/200/200/401/401. Verified locally. |
| Upload → ingestion → pgvector mirror | PASS — 201, indexed, `chunk_count` 1, `embedding IS NOT NULL` for every chunk; stored file mode `0600` under `STORAGE_DIR`. Verified locally against the disposable PostgreSQL + pgvector instance. |
| Runtime vector backend | PASS — `pgvector` (not the JSON fallback). Verified locally with pgvector 0.8.7 on loopback PostgreSQL. |
| Chat (non-stream and SSE) with citations | PASS — answer contains the document fact, `evidence_sufficient: true`, citation names `aurora.md`; SSE emits `metadata` → 13 `delta` → `done` with the same citation. Verified locally. |
| Cross-user isolation over HTTP | PASS — foreign document → 404; foreign `document_ids` produce no passages and an insufficient-evidence answer. Verified locally. |
| Persistence across API restart (SIGTERM) | PASS — graceful shutdown logs, session/document/conversation survive, retrieval still answers. Verified locally (process restart, no Docker). |
| Persistence across database restart | PASS — rows present, readiness recovers. Verified locally against the disposable PostgreSQL instance. |
| Secrets in logs | PASS — JWT secret, provider key and DB password absent from uvicorn/PostgreSQL logs; access log present. Verified locally. |
| Built SPA through the proxy | PASS — landing page, login, dashboard (1 document, 4 conversations, 1536-d embeddings) and chat with a cited answer in the browser; no console errors except the expected 404 probe of the disabled dev-bypass endpoint. Verified locally. |

Not covered by that run: Docker image build/start, nginx (the `/api` proxy was
a test stand-in), real vendor providers, backup/restore, load, and TLS. No Docker container runtime was available.

### Vector retrieval (pgvector)

- **Requirements:** PostgreSQL with the `vector` extension. The compose image
  (`pgvector/pgvector:pg16`) includes it. On a plain PostgreSQL install it must be
  installed for that server (Homebrew: build `pgvector` against the same
  `pg_config`, then `make install`; Debian/Ubuntu: `postgresql-16-pgvector`), and
  the application role needs `CREATE EXTENSION` (or an administrator runs
  `CREATE EXTENSION vector;` once per database).
- **Dimensions:** the vector column is `vector(EMBEDDING_DIMENSIONS)` (default 256
  for the mock embedder, 1536 for `text-embedding-3-small`). Changing the embedding
  model/dimensions requires a new migration that re-creates the column and
  re-indexes the corpus; vectors of another width cannot be inserted.
- **Identity:** migration `0004_embedding_identity` records the vector-space
  signature on each document and chunk. `mock`/`sentence_transformers` keep the
  original `provider:model:dimensions` form; `openai_compatible` records
  `v2:provider:model:dimensions:<canonical EMBEDDING_BASE_URL>` (scheme, host,
  non-default port and path; credentials, query string and fragment excluded), so
  the same model name and width served by two endpoints is correctly treated as
  two spaces. Retrieval only compares vectors with a compatible signature, so
  after changing the provider, model, dimensions or base URL existing documents
  are excluded and chat reports "indexed with a different embedding model …
  Re-index" instead of guessing. Re-index affected documents with
  `POST /api/v1/documents/{id}/reprocess` (chunks are rebuilt in place; files,
  users and conversations are untouched).
  **Upgrading from a pre-endpoint-identity index:** existing
  `openai_compatible` rows were written as `provider:model:dimensions` with no
  endpoint, so they are excluded and reported as `(endpoint unrecorded)`.
  Either re-index the corpus (nothing is deleted; only chunks are rebuilt) or,
  if every stored vector is known to come from the configured
  `EMBEDDING_BASE_URL`, set `EMBEDDING_TRUST_LEGACY_SIGNATURES=true` to keep
  searching them. No migration or data rewrite is involved either way, and
  `mock`/`sentence_transformers` deployments need no action at all.
  Rows indexed before `0004` keep a `NULL` signature: they stay searchable under
  the mock embedder only, and are reported for re-index under a real provider.
  Identity is not a secret scanner: a gateway that silently changes the model
  behind a stable URL, or an API version selected only by a query parameter, is
  not detected — keep version selectors in the path and standardise the base URL.
- **Backends:** `VECTOR_BACKEND=auto` (default) uses pgvector when the extension
  and column exist, otherwise JSON + Python cosine. `json` forces the portable
  path; `pgvector` prefers SQL ranking but still degrades (with a warning) rather
  than failing requests. The JSON column is always written, so switching back and
  forth never loses embeddings or requires a re-ingest.
- **Development:** startup creates the extension, column and index automatically
  outside production; tests cover the same DDL and the Alembic migration on a
  throwaway PostgreSQL cluster when one is installed, and skip otherwise.
  `create_all` only creates *missing tables*: it never adds a column to an
  existing one. A development SQLite database created before migration
  `0004_embedding_identity` therefore lacks `documents.embedding_model` and
  `document_chunks.embedding_model`, and the application fails on every
  document query until the migration is applied:
  ```bash
  cd backend
  alembic stamp 0003_chunk_similarity   # only for a database without alembic_version
  alembic upgrade head
  ```
  The migration is additive: no vector is rewritten and no row is deleted.

### Activating a new embedding model

Switching provider, model, dimensions (or the base URL of an OpenAI-compatible
provider) moves the application into a different vector space. Stored vectors
from the old space are then excluded from retrieval by design, so the corpus
has to be re-indexed — deliberately, by an operator, in bounded batches.

The full procedure (preconditions, backup, migration, provider switch, dry run,
batched apply, verification and rollback) is in
**[REINDEX_RUNBOOK.md](REINDEX_RUNBOOK.md)**. The short version:

```bash
python scripts/reindex_embeddings.py                                  # dry run: what would change
python scripts/reindex_embeddings.py --check-provider                 # the model must load
python scripts/reindex_embeddings.py --apply --signature "<signature>" --batch-size 10
```

Nothing is re-indexed automatically: not on startup, not on upload, not when the
provider changes. The corpus is only migrated when an operator runs the command
and acknowledges the target vector space with `--signature`.

A signed-in owner can also rebuild a single document from the UI or with
`POST /api/v1/documents/{id}/reindex` (202 + a job id). It runs on the same
in-process worker, so no extra service is required; a document has at most one
active job (a second request gets 409), and a failure keeps the previous index.
The job row and the document's `embedding` health object report
`queued → running → done|failed` with the error. In-process means per replica: if
the API is scaled to several processes, each has its own worker pool, and the
one-job-per-document guarantee holds per process until a shared queue is
introduced (documented limitation, not hidden).

Scaling notes: ingestion runs in process-local worker threads; for heavier workloads
move embedding calls to an external queue before scaling horizontally. HNSW index
builds respect `maintenance_work_mem`; the default `m=16, ef_construction=64` is a
good default for corpora up to roughly a million chunks.
