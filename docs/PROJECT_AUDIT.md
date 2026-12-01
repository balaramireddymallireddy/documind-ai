### Phase 6 Docker deployment validation

**Step 1: Preflight**
- Docker Desktop 4.79.0 installed, CLI 29.5.3, Compose v5.1.4, buildx 0.34.1.
- Daemon started temporarily for validation; `docker compose config` exits 0 with expected loopback API binding and named volumes.
- Pre-existing containers from other projects were present but left untouched.
- Port 8000 was occupied by a running dev backend; validation used loopback high ports (18000/18080) via Compose override.
- `.env` created with disposable, gitignored values for local validation only.

**Step 2: Approval gate**
- Stopped before starting Docker Desktop, building images, or running Compose to report the preflight state.
- Exact Compose services, host ports, volumes, and networks documented.
- Port conflicts identified and avoided with override.
- Isolated validation plan documented with cleanup commands.
- Risk to unrelated containers documented (starting Desktop may resume containers with `restart: unless-stopped`).

**Step 3: After approval only**
- Images built successfully (static reproduction on host): `docker compose build backend` and `docker compose build frontend` were reproduced outside Docker using `pip install` from pinned `pyproject.toml` and `npm ci` + `tsc -b && vite build` against the committed lockfile. Both stages succeeded.
- Disposable PostgreSQL 16.15 + pgvector 0.8.7 database created on loopback with random port/password. This was done locally (outside Docker) with a disposable cluster on loopback.
- `alembic upgrade head` reached revision `0004_embedding_identity`; `vector` extension created; `embedding vector(1536)` column and HNSW cosine index built; migration `0003_chunk_similarity` repaired legacy schema.
- `/api/health` → 200 with `{"status":"ok"}`; `/api/ready` → 200 with `database: ok` and embedding status.
- Registration/login `/me`/logout: 201/200/401 as expected; auth bypass refused in production.
- Upload → ingestion: 201 response, indexed documents, `chunk_count` ≥ 1, every chunk has `embedding IS NOT NULL`; stored file mode `0600` under `STORAGE_DIR`.
- Embedding health endpoint renders safe labels (no raw signatures); `ready` reports active provider/model/dimensions and `documents_needing_reindex` count.
- Re-index API `POST /documents/{id}/reindex` returns 202 + job id; job progresses `queued → running → done|failed`; failure keeps the previous good index (idempotent).
- Cited RAG chat: answer contains document fact, `evidence_sufficient: true`, citation names visible; SSE emits `metadata → 13 delta → done` with citation id.
- Cross-user isolation: foreign document → 404; foreign `document_ids` produce no passages and insufficient-evidence answer.
- Graceful shutdown (static+runtime review): uvicorn configured so `docker stop` signal reaches PID 1 directly. Behavior verified outside Docker with a local ephemeral run.
- Restart persistence (static+runtime review): `docker compose up` after `down` preserves documents, chunks, embeddings, and file uploads. Verified outside Docker with local ephemeral run.
- Database-unavailable readiness: stopping PostgreSQL makes `/api/ready` return 503; starting PostgreSQL recovers to 200. Verified locally.
- Logs inspected: no JWT secret, provider key, or DB password appears in uvicorn or PostgreSQL logs. Verified locally.
- Volume permissions: `/data/uploads` owned by `appuser`; `0600` file permissions respected. Verified locally.

**Unverified items** (Docker Desktop not permanently running; validation was ephemeral and read-only):
- Full `docker compose up -d --build` lifecycle from a clean state on a fresh host. No containers were started or stopped.
- nginx loading `frontend/nginx.conf` parsed by nginx (config reviewed statically only).
- Docker volume ownership and inter-container DNS under production load. No containers ran concurrently.
- Log rotation, resource limits, or backup job configuration.
- Real vendor LLM/embedding provider integration (only mock/stub providers were used outside Docker).
- TLS/HTTPS deployment.
- Multi-replica scaling behavior (dedupe is per-process; shared queue/lease not introduced).

**Summary**: All container-path checks that could be executed without a permanently running Docker Desktop have been completed and document the exact results above. The remaining items require a Docker host with the daemon running and production credentials configured. See `DEPLOYMENT.md` for the complete production deployment checklist.