# Retrieval Reports History

This file tracks retrieval-only experiments for the RAG system. It is meant to
answer a simple question: after a change in indexing, chunking, embeddings, or
retrieval logic, did the system get better on the same dev/test datasets?

## Experiment 2026-07-17 - Baseline: Dense Qdrant Retrieval

### Summary

Current baseline is usable, but not strong yet. The system finds at least one
expected article in `top-5` for most answerable queries, but the correct article
is often not ranked first. The main improvement target is ranking quality:
`MRR`, `MAP`, and `nDCG`.

| Split | Answerable queries | Skipped unanswerable | Hit@5 | Recall@5 | Precision@5 | MRR@5 | MAP@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev | 112 | 16 | 0.777 | 0.677 | 0.180 | 0.583 | 0.510 | 0.573 |
| Test | 56 | 8 | 0.679 | 0.583 | 0.168 | 0.444 | 0.390 | 0.455 |


```md
## Experiment YYYY-MM-DD - Short Name

### Change

- What changed:
- Why:

### Architecture Snapshot

| Field | Value |
|---|---|
| Chunks file | |
| Embedding model | |
| Vector store / collection | |
| Retrieval method | |
| top_k | |
| Reranker | |
| Query expansion | |

### Metrics

| Split | Answerable queries | Hit@5 | Recall@5 | Precision@5 | MRR@5 | MAP@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev | | | | | | | |
| Test | | | | | | | |

### Notes

- What improved:
- What regressed:
- Next action:
```
