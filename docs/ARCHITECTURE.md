# Architecture

```mermaid
flowchart LR
    A[React + TypeScript frontend] -->|HTTPS /api/v1| B[FastAPI backend]
    B --> C[Auth / ownership layer]
    B --> D[SQLAlchemy ORM]
    D --> E[(PostgreSQL + pgvector)]
    B --> F[Ingestion workers: PDF/TXT/MD/DOCX]
    F --> E
    B --> G[Retriever: vector + optional hybrid RRF]
    G --> E
    B --> H[Grounded generator + citation validator]
    H --> I[LLM provider interface: OpenAI-compatible or mock]
```

## Modules

- `app/api/v1` — REST routing under `/api/v1` (auth, documents, chat, dashboard, evaluation).
- `app/security` — password hashing (bcrypt), JWT sessions, rate limiting.
- `app/ingestion` — content-typed parsing, chunking with page/section metadata, background worker threads, idempotent reprocessing.
- `app/rag` — embedding providers (mock or OpenAI-compatible), retrieval with per-user SQL scoping, context construction from untrusted `<source>` blocks, mock/real generation, citation validation.
- `app/evaluation` — authored dataset, metrics engine, JSON/Markdown reports.
- `app/models` — ownership-scoped relational schema; migrations live in `alembic/`.

SQLite is used for tests/dev; PostgreSQL + pgvector is the production target (docker-compose).
