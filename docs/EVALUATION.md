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
cd backend && python scripts/run_evaluation.py --out reports
```

Reports: `reports/evaluation_report.json` (machine-readable) and `reports/evaluation_report.md`.
The latest executed run (mock embedding + mock LLM, vector retrieval, 2026-10-19):
Recall@k 1.0 · fact hit 1.0 · citation validity 1.0 · refusal 1.0 · avg latency ≈ 4 ms.

Limitations: dataset is small (6 cases); no chunk-level labels (MRR stays 0 because no relevant_chunk_ids are labeled); results only describe the configured providers.
