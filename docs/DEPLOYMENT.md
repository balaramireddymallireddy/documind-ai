# Deployment

1. Copy `.env.example` → `.env`, set `JWT_SECRET`, `POSTGRES_PASSWORD` and provider URLs/keys.
2. Build and start: `docker compose up -d --build`
   - `db` — pgvector/pg16 image, no published ports, persistent volume.
   - `backend` — migrations run automatically at container start (`alembic upgrade head`).
   - `frontend` — built React app served by nginx with `/api` reverse proxy on port 8080.
3. Verify: `curl localhost:8000/api/health` and `curl localhost:8000/api/ready`.
4. Data: DB volume `pgdata`; uploaded files under volume `uploads` with 0600 file permissions.

Without Docker: run PostgreSQL with the pgvector extension, set `DATABASE_URL`, then
`pip install -e backend` deps, `alembic upgrade head`, `uvicorn app.main:app`, and
`cd frontend && npm run build` (serve `dist/` with any static server proxying `/api`).

Scaling notes: ingestion runs in process-local worker threads; for heavier workloads
move embedding calls to an external queue before scaling horizontally.
