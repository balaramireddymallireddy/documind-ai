# Embedding comparison

- Baseline: `mock:mock-embed-1:256` · mode `hybrid` · 11 documents (distractors: False)
- Candidate: `sentence_transformers:sentence-transformers/all-MiniLM-L6-v2:384` · mode `hybrid` · 11 documents (distractors: False)

| Metric | Baseline | Candidate | Δ (cand − base) |
|---|---|---|---|
| chunk_recall_at_1 | 0.587 | 0.7609 | +0.1739 |
| chunk_recall_at_3 | 1.0 | 0.9783 | -0.0217 |
| chunk_recall_at_k | 1.0 | 1.0 | +0.0000 |
| document_recall_at_1 | 0.6087 | 0.7826 | +0.1739 |
| document_recall_at_3 | 1.0 | 0.9783 | -0.0217 |
| document_recall_at_k | 1.0 | 1.0 | +0.0000 |
| mrr | 0.8261 | 0.9058 | +0.0797 |
| top1_relevant_source_rate | 0.6522 | 0.8261 | +0.1739 |
| expected_fact_hit_rate | 1.0 | 1.0 | +0.0000 |
| citation_precision_vs_labels | 0.9524 | 1.0 | +0.0476 |
| unsupported_answer_rate | 0.0 | 0.0 | +0.0000 |
| false_refusal_rate | 0.0 | 0.0 | +0.0000 |
| behaviour_pass_rate | 1.0 | 1.0 | +0.0000 |
| retrieval_latency_ms_avg | 1.08 | 5.04 | +3.9600 |

Case-level: 6 improved, 3 regressed, 15 unchanged of 24 labelled cases.

Positive Δ is better for recall/MRR/fact/citation metrics; negative Δ is better for unsupported-answer, false-refusal and latency metrics.

## Changed cases

- **factual-date** (factual, regressed): ranks [1] → [2], chunk recall 1.0 → 1.0, MRR Δ -0.5000, sufficiency True → True, retrieval 1 → 5 ms
  - Q: When did the Atlas Programme start?
- **table-amount** (table, regressed): ranks [2] → [3], chunk recall 1.0 → 1.0, MRR Δ -0.1667, sufficiency True → True, retrieval 1 → 5 ms
  - Q: What is the equipment budget for the Atlas Programme?
- **table-count-scientists** (table, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 1 → 5 ms
  - Q: How many research scientists work on the Atlas Programme?
- **multi-document-comparison** (multi-document, regressed): ranks [1, 2] → [2, 4], chunk recall 1.0 → 1.0, MRR Δ -0.5000, sufficiency True → True, retrieval 2 → 6 ms
  - Q: Compare the 2024 total budget of the Atlas Programme with the total cost of the Helios Solar Programme.
- **calculation-percent-change** (calculation, improved): ranks [2, 3] → [1, 3], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 1 → 5 ms
  - Q: What was the percentage change in the total Atlas Programme budget between 2023 and 2024?
- **calculation-difference** (calculation, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 1 → 6 ms
  - Q: What is the difference between the Orion grant and the Lyra grant?
- **calculation-sum** (calculation, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 1 → 5 ms
  - Q: What is the combined total of the Orion grant and the Lyra grant?
- **calculation-currency-mismatch** (calculation, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency False → False, retrieval 1 → 5 ms
  - Q: What is the combined total of the Orion grant and the Vega grant?
- **irrelevant-competitor** (irrelevant-competitor, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 1 → 5 ms
  - Q: When is the east entrance badge reader being replaced?

```json
{
  "improved": 6,
  "regressed": 3,
  "unchanged": 15,
  "cases_total": 24
}
```
