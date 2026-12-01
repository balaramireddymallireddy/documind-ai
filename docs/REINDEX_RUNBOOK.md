# Re-index runbook: activating a new embedding model

This runbook describes how to move a running deployment from one embedding
vector space to another (for example `mock / mock-embed-1 / 256` to
`sentence_transformers / sentence-transformers/all-MiniLM-L6-v2 / 384`).

Nothing in this document has been executed against the development
environment. Every command below is run by an operator, in an approved
maintenance window, with a backup in place.

## What changes and what does not

| | |
|---|---|
| Changes | the stored vectors (`document_chunks.embedding_json`), the pgvector mirror, `documents.embedding_model` / `document_chunks.embedding_model`, the document status |
| Never changes | document ids, owners, original files, filenames, metadata, conversations, messages, collections, permissions, user accounts |
| Never happens automatically | no re-index runs on startup, on upload, on model load or on a provider change; only the explicit CLI does it |

## Why a re-index is required

Vectors from two different models are not comparable. The application stores
the vector-space signature (`provider:model:dimensions`, plus the canonical
endpoint for OpenAI-compatible providers) with every document and chunk, and
retrieval only compares chunks whose signature matches the active provider.
After a provider switch the old chunks are therefore *excluded* from search:
they are reported as needing a re-index instead of producing confidently
wrong similarities. The re-index replaces them.

## 0. Preconditions

1. **Backup.** Take a database backup (`pg_dump` on PostgreSQL, a file copy of
   `docstore/` plus the SQLite file on the development setup).
2. **Migration applied.** The additive migration `0004_embedding_identity`
   must be applied *before* the new code starts:
   ```bash
   cd backend
   alembic upgrade head        # adds documents.embedding_model / document_chunks.embedding_model
   ```
   The columns are nullable and additive: existing rows keep `NULL`, no vector
   is rewritten, and no data is deleted. A database that was created with
   `create_all` (the development SQLite file) has no `alembic_version` table;
   stamp it first so Alembic knows where it stands:
   ```bash
   alembic stamp 0003_chunk_similarity
   alembic upgrade head
   ```
3. **Provider installable.** The optional dependency is not part of the base
   install:
   ```bash
   cd backend
   pip install -e ".[embeddings]"          # sentence-transformers + torch
   ```
4. **Weights present locally.** Download them once, outside the request path:
   ```bash
   python -c "from sentence_transformers import SentenceTransformer; \
              SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
   ```
   In production, set `EMBEDDING_LOCAL_FILES_ONLY=true` so a request can never
   download weights.

## 1. Check the provider before touching the corpus

```bash
python scripts/reindex_embeddings.py --check-provider
```

The command loads the configured model and prints the provider, the model and
the load time. It exits non-zero when the provider cannot produce vectors.
A broken provider is never replaced by the mock embedder: the run aborts.

## 2. Switch the configuration (approved window)

```bash
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSIONS=384
EMBEDDING_DEVICE=cpu
EMBEDDING_LOCAL_FILES_ONLY=true
```

`EMBEDDING_DIMENSIONS` must match the model output (384 for MiniLM-L6-v2).
A mismatch is refused by the provider with an actionable error rather than
silently writing wrong-width vectors.

On PostgreSQL with pgvector, the mirrored column is dimension-bound
(`vector(256)` today). Either rebuild it to the new width before re-indexing
or keep `VECTOR_BACKEND=json` until the index is rebuilt; the application
falls back to JSON cosine ranking and never writes a 384-dimensional vector
into a `vector(256)` column.

Restart the service only after the migration is applied and the configuration
is in place.

## 3. Plan the migration (read-only)

```bash
python scripts/reindex_embeddings.py
```

The plan prints the target signature, the number of documents per state
(current / stale / pending / failed) and how many documents would be
re-embedded. Nothing is written. Use `--owner` to scope the plan to one
account and `--document` to scope it to specific ids.

## 4. Apply the migration in batches

```bash
python scripts/reindex_embeddings.py --apply --signature "<signature from step 3>" --batch-size 10
```

* `--apply` is required; without it the command is a dry run.
* `--signature` is required with `--apply` and must equal the active
  signature. The operator therefore states *which* vector space is written;
  a changed environment (different model, width or endpoint) aborts the run.
* Documents are processed in bounded batches; every document is attempted
  independently, so one broken file cannot block the corpus.
* A retry is safe: the chunk rows of a document are replaced in one
  transaction, so a retry cannot create duplicates.
* A failing document keeps its previous index, its previous signature and its
  previous status; the failure is reported per document and in the summary.

Progress and summary look like this:

```
Re-indexing 3 document(s) with sentence_transformers:sentence-transformers/all-MiniLM-L6-v2:384 (batch size 10)
  ok    8f2c…  42 chunks  1830ms  (mock:mock-embed-1:256 -> sentence_transformers:…:384)
  fail  91ab…  Stored document file is missing.  (previous state kept: mock:mock-embed-1:256)
  ok    4c07…  12 chunks  640ms  (mock:mock-embed-1:256 -> sentence_transformers:…:384)

processed=3 succeeded=2 failed=1
```

## 5. Verify

```bash
curl -s localhost:8000/api/ready | python -m json.tool
```

```json
{
  "status": "ready",
  "database": "ok",
  "providers": { "embedding": "sentence_transformers", "llm": "mock" },
  "embeddings": {
    "status": "ready",
    "provider": "sentence_transformers",
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "dimensions": 384,
    "label": "sentence_transformers / sentence-transformers/all-MiniLM-L6-v2 (384 dims)",
    "fingerprint": "b1e6f4c9a2d3",
    "model_available": true,
    "documents_total": 36,
    "documents_stale": 0,
    "documents_missing": 0,
    "documents_needing_reindex": 0,
    "reasons": []
  }
}
```

* `documents_needing_reindex: 0` — the corpus is in one vector space.
  `documents_missing` counts documents marked indexed that hold no vectors;
  they need a reprocess, not a re-embed.
* The probe reports a provider/model/width `label` and an opaque `fingerprint`
  instead of the raw signature, because it is unauthenticated and an
  `openai_compatible` signature contains the gateway URL. The exact signature
  is printed by the CLI plan for the operator.
* `GET /api/v1/embeddings/status` (signed in) reports the same counts for the
  requesting user and lists the documents that still need a re-index, with safe
  `stored_label` / `stored_fingerprint` values.
* Ask a question against a re-indexed document and check the citation.
* `GET /api/v1/documents` shows `index_state: "current"` for every document;
  a document that was missed shows `index_state: "stale"` (or `missing` when it
  has no vectors) and is excluded from search until it is fixed. Each record
  also carries `embedding.reason` and `embedding.recommended_action`.
* A single document can be rebuilt from the Documents page (the row shows an
  "Re-index" action when it is stale, with a cost confirmation) or with
  `POST /api/v1/documents/{id}/reindex`. The response is 202 plus a job id; the
  document then reports `queued`, `reindexing`, and finally `current` — or keeps
  its previous index with a failed job and a visible error if the provider fails.
  A second request while a job is active is refused with 409, so two operators
  or two browser tabs cannot start parallel swaps of the same document.

## 6. Rollback

| Situation | Action |
|---|---|
| The re-index itself failed for some documents | Nothing to roll back: the failed documents kept their previous index. Re-run the command after fixing the cause (missing file, unreadable content). |
| The provider switch must be undone | Set the previous configuration (`EMBEDDING_PROVIDER=mock`, `EMBEDDING_MODEL=mock-embed-1`, `EMBEDDING_DIMENSIONS=256`), restart, and re-run the re-index with the *old* signature. The original files and metadata were never touched, so the old vector space can be rebuilt — this costs one more embedding pass, not data loss. |
| The migration must be undone | `alembic downgrade 0003_chunk_similarity` drops the two `embedding_model` columns. **Only** do this when the stored signatures are not needed any more: after the downgrade every chunk looks like an unversioned legacy row, and compatibility can no longer be verified per document (they are treated as mock-space rows and reported as needing a re-index under a real provider). |
| The whole deployment must go back | Restore the database backup and the `docstore/` directory taken in step 0. |

Rolling the *configuration* back is always safe: the application never mixes
vector spaces, so a mismatch degrades to "this document needs a re-index"
rather than to wrong answers.

## Operational notes

* The re-index is CPU-bound: MiniLM on CPU embeds roughly 10-30 short chunks
  per second per core. Size `--batch-size` to the machine, not to the corpus.
* The status column of a document flips to `processing` while it is being
  re-embedded and returns to `indexed` afterwards; a document that is being
  re-indexed is briefly not searchable. Plan the window accordingly.
* The corpus is not re-indexed on startup, ever. If the provider changes
  without an operator running the command, the application keeps serving the
  compatible part of the corpus and reports the rest as stale.
