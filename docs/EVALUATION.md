# Evaluation

Dataset: 2 authored documents (science report, HR handbook) + 6 cases (5 answerable, 1 unanswerable) at `app/evaluation/dataset/default-v1.json`.

What is measured by real runs:
- **Recall@k (document level)** — the relevant document is retrieved for each case.
- **Expected-fact hit rate** — authored expected facts appear in the generated answer or the cited excerpt (deterministic string matching; a signal, not proof).
- **Unanswerable refusal rate** — the unanswerable case must not be answered.
- **Citation validity** — citations render only to passages actually retrieved.
- **Latency** — retrieval and end-to-end timing.

Run it:

```
# from the repository root, with the backend virtualenv active
python scripts/run_evaluation.py --out reports
```

Reports: `reports/evaluation_report.json` (machine-readable) and `reports/evaluation_report.md`.
The latest executed run (mock embedding + mock LLM, hybrid retrieval, 2026-10-20):
Recall@k 1.0 · fact hit 1.0 · citation validity 1.0 · refusal 1.0 · MRR 0.0 · avg latency 0 ms.
Latency is near-zero because both providers are deterministic in-process mocks and the
report truncates to integer milliseconds; it is not a production latency measurement.

Limitations: dataset is small (6 cases); the default dataset labels documents only, so MRR is
0 for it (add `relevant_chunks` anchors to a case to measure chunk ranking); results only
describe the configured providers. The real-model runs below use `stress-v1`, not this
6-case set, and keep the LLM on the deterministic mock.

## Stress suite (`stress-v1`)

A larger, synthetic, privacy-safe corpus at `app/evaluation/stress_dataset/stress-v1.json`:
11 documents and 24 labelled cases covering names, dates, roles, amounts, skills,
identifiers, tables, bullets, headings, adjacent sentences, multi-document answers,
conflicting versions, missing evidence, calculations (percentage change, difference, sum,
currency and unit mismatches), identifiers containing a year, similar names, irrelevant
high-scoring passages, prompt injection, and citation-marker handling. It is deliberately
kept out of `dataset/` so the product Evaluation page keeps its authored set.

Retrieval and answering are measured separately:

- **Retrieval** (`build_passages`): chunk Recall@1/@3/@k, document Recall@k, MRR of the
  first relevant chunk, and whether the top-ranked chunk is labelled relevant. Labels are
  text anchors resolved against the indexed chunks, so they survive re-indexing; a label
  that stops resolving fails the run instead of inflating a metric.
- **Answering** (`answer_question`): expected-fact hit rate, citation validity (an
  invariant of the pipeline), citation precision against labelled passages, unsupported
  answer rate, refusal rate on unanswerable questions, false-refusal rate, conflict
  handling, calculation correctness and injection safety.

Run it in a temporary database (never the development database):

```
python scripts/run_rag_stress.py            # prints metrics
python scripts/run_rag_stress.py --json /tmp/stress.json
```

The pytest suites (`test_rag_stress_matrix.py`, `test_rag_stress_metrics.py`,
`test_citation_hardening.py`) assert the same behaviour and floor the measured metrics so
a regression fails the build. Unless a real provider is configured, those numbers describe
the deterministic mock providers only.

## Real embeddings (`sentence_transformers`)

The local provider uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, CPU).
Install and warm it explicitly; importing the app or running the normal test suite never
imports torch or downloads weights:

```bash
pip install -e "backend[embeddings]"
python -c "from app.rag.providers import preload_embedding_model; print(preload_embedding_model())"
```

Configure it **only after re-indexing**: stored vectors are stamped with their
vector-space signature (`provider:model:dimensions`, plus the canonical endpoint for
OpenAI-compatible APIs), and retrieval never compares different signatures. Switching
the provider without re-indexing leaves old documents out of retrieval and the chat
endpoint responds with an explicit re-index message instead of pretending the corpus is
empty. The stress report's `measured_on.embedding_signature` uses the same helper, so it
records exactly the identity the run indexed with.

```env
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSIONS=384
EMBEDDING_DEVICE=cpu
EMBEDDING_LOCAL_FILES_ONLY=true
```

Run the stress suite with either provider in a scratch database (never the dev database):

```bash
python scripts/run_rag_stress.py --json reports/embedding-eval/mock-stress.json
python scripts/run_rag_stress.py --provider sentence_transformers \
  --model sentence-transformers/all-MiniLM-L6-v2 --dimensions 384 \
  --json reports/embedding-eval/minilm-stress.json \
  --compare reports/embedding-eval/mock-stress.json
```

`--distractors` indexes `stress_dataset/distractors-v1.json` (13 unlabelled near-duplicate,
archived and lexically similar documents) to test robustness on a larger corpus without
touching any label.

### Measured on 2026-10-20 (hybrid retrieval, deterministic mock LLM)

Executed on this machine (macOS, CPU, Python 3.11, SQLite scratch database). Model weights
were downloaded and actually loaded; `model_load_ms` and peak RSS come from
`preload_embedding_model()` and `resource.getrusage(RUSAGE_SELF)` in the runner. Retrieval
latency is the mean per-case `build_passages` wall time (integer ms, so ±1 ms).

| Corpus (chunks) | Embedder | Chunk R@1 | R@3 | R@6 | Doc R@1 | Doc R@3 | Doc R@6 | MRR | Top-1 relevant | Retrieval ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stress-v1 (12) | mock hash, 256d | 0.5870 | 1.0000 | 1.0000 | 0.6087 | 1.0000 | 1.0000 | 0.8261 | 0.6522 | 1.08 |
| stress-v1 (12) | MiniLM-L6-v2, 384d | 0.7609 | 0.9783 | 1.0000 | 0.7826 | 0.9783 | 1.0000 | 0.9058 | 0.8261 | 5.04 |
| + distractors (25) | mock hash, 256d | 0.5435 | 0.9348 | 1.0000 | 0.5652 | 0.9348 | 1.0000 | 0.7681 | 0.6087 | 1.96 |
| + distractors (25) | MiniLM-L6-v2, 384d | 0.7174 | 0.8913 | 1.0000 | 0.7391 | 0.8913 | 1.0000 | 0.8659 | 0.7826 | 6.54 |

Answer metrics were identical: expected-fact hit rate 1.0, citation precision 1.0 with
distractors (0.9524 mock without), unsupported-answer rate 0.0, false-refusal rate 0.0,
refusal rate 1.0 on unanswerable questions, 0/24 behaviour failures for every run. That is
because the LLM stayed on the deterministic extractive mock; these runs say nothing about
real LLM generation.

Resources measured by the runner: MiniLM load 5.3–6.2 s, peak RSS 472 MB (vs 84 MB with the
mock). Per-question retrieval rose from ~1–2 ms to ~5–7 ms on this corpus. The model is
cached per process, so the load cost is paid once.

Case-level changes on stress-v1 (6 improved, 3 regressed, 15 unchanged): MiniLM moved
`table-count-scientists`, the three grant calculations, the percent-change calculation and
`irrelevant-competitor` to rank 1; `factual-date`, `table-amount` and
`multi-document-comparison` moved from rank 1/2 to rank 2/4 while staying within top-6. With
distractors, `factual-date`/`factual-location`/`table-amount` regressed to ranks 3–4 and four
other cases improved. The date/location regressions are consistent with MiniLM's semantic
space preferring paraphrase-heavy prose over terse tabular facts; the hybrid lexical RRF
stage keeps all of them retrievable at R@6. Files:
`reports/embedding-eval/comparison-stress.md` and `comparison-stress-distractors.md`.

**Limitations.** The corpus is still small (12–25 chunks, 24 labelled cases), so these are
directional results, not broad performance claims. Labels are text anchors, the answerer is
deterministic, and latency was measured on one machine with a warm model and a local SQLite
database. A larger corpus with denser chunks is needed before changing the default provider;
the default remains `mock` and activation is not part of this work.
