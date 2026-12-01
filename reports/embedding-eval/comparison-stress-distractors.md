# Embedding comparison

- Baseline: `mock:mock-embed-1:256` · mode `hybrid` · 24 documents (distractors: True)
- Candidate: `sentence_transformers:sentence-transformers/all-MiniLM-L6-v2:384` · mode `hybrid` · 24 documents (distractors: True)

| Metric | Baseline | Candidate | Δ (cand − base) |
|---|---|---|---|
| chunk_recall_at_1 | 0.5435 | 0.7174 | +0.1739 |
| chunk_recall_at_3 | 0.9348 | 0.8913 | -0.0435 |
| chunk_recall_at_k | 1.0 | 1.0 | +0.0000 |
| document_recall_at_1 | 0.5652 | 0.7391 | +0.1739 |
| document_recall_at_3 | 0.9348 | 0.8913 | -0.0435 |
| document_recall_at_k | 1.0 | 1.0 | +0.0000 |
| mrr | 0.7681 | 0.8659 | +0.0978 |
| top1_relevant_source_rate | 0.6087 | 0.7826 | +0.1739 |
| expected_fact_hit_rate | 1.0 | 1.0 | +0.0000 |
| citation_precision_vs_labels | 1.0 | 1.0 | +0.0000 |
| unsupported_answer_rate | 0.0 | 0.0 | +0.0000 |
| false_refusal_rate | 0.0 | 0.0 | +0.0000 |
| behaviour_pass_rate | 1.0 | 1.0 | +0.0000 |
| retrieval_latency_ms_avg | 1.96 | 6.54 | +4.5800 |

Case-level: 8 improved, 4 regressed, 12 unchanged of 24 labelled cases.

Positive Δ is better for recall/MRR/fact/citation metrics; negative Δ is better for unsupported-answer, false-refusal and latency metrics.

## Changed cases

- **factual-date** (factual, regressed): ranks [1] → [4], chunk recall 1.0 → 1.0, MRR Δ -0.7500, sufficiency True → True, retrieval 2 → 7 ms
  - Q: When did the Atlas Programme start?
- **factual-location** (factual, regressed): ranks [1] → [3], chunk recall 1.0 → 1.0, MRR Δ -0.6667, sufficiency True → True, retrieval 2 → 6 ms
  - Q: Where is the headquarters of the Atlas Programme?
- **table-amount** (table, regressed): ranks [1] → [3], chunk recall 1.0 → 1.0, MRR Δ -0.6667, sufficiency True → True, retrieval 2 → 7 ms
  - Q: What is the equipment budget for the Atlas Programme?
- **table-count** (table, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 2 → 6 ms
  - Q: How many field engineers work on the Atlas Programme?
- **table-count-scientists** (table, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 2 → 6 ms
  - Q: How many research scientists work on the Atlas Programme?
- **adjacent-sentence** (adjacent-sentence, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 2 → 6 ms
  - Q: Who operates the Atlas satellite relays?
- **multi-document-comparison** (multi-document, regressed): ranks [1, 2] → [2, 4], chunk recall 1.0 → 1.0, MRR Δ -0.5000, sufficiency True → True, retrieval 2 → 7 ms
  - Q: Compare the 2024 total budget of the Atlas Programme with the total cost of the Helios Solar Programme.
- **calculation-percent-change** (calculation, improved): ranks [3, 4] → [1, 5], chunk recall 1.0 → 1.0, MRR Δ +0.6667, sufficiency True → True, retrieval 2 → 6 ms
  - Q: What was the percentage change in the total Atlas Programme budget between 2023 and 2024?
- **calculation-difference** (calculation, improved): ranks [3] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.6667, sufficiency True → True, retrieval 2 → 8 ms
  - Q: What is the difference between the Orion grant and the Lyra grant?
- **calculation-sum** (calculation, improved): ranks [6] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.8333, sufficiency True → True, retrieval 2 → 7 ms
  - Q: What is the combined total of the Orion grant and the Lyra grant?
- **calculation-currency-mismatch** (calculation, improved): ranks [3] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.6667, sufficiency False → False, retrieval 2 → 7 ms
  - Q: What is the combined total of the Orion grant and the Vega grant?
- **irrelevant-competitor** (irrelevant-competitor, improved): ranks [2] → [1], chunk recall 1.0 → 1.0, MRR Δ +0.5000, sufficiency True → True, retrieval 2 → 7 ms
  - Q: When is the east entrance badge reader being replaced?

```json
{
  "improved": 8,
  "regressed": 4,
  "unchanged": 12,
  "cases_total": 24
}
```
