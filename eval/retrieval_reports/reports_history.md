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


## Experiment 2026-07-18 - Article Numbers + Title BM25

### Change

- What changed: Now we parse article numbers from text (i.e. "12.5.1") and return it as first chunk in list. Also now the title in db is indexed, so in case of typing "What is Computer Vision" user will get a strong match with the artilces that have "Computer vision" in title.
- Why: It makes our search much better and reliable.

### Metrics

| Split | Answerable queries | Skipped unanswerable | Hit@5 | Recall@5 | Precision@5 | MRR@5 | MAP@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev | 112 | 16 | 0.982 | 0.949 | 0.263 | 0.868 | 0.830 | 0.872 |
| Test | 56 | 8 | 0.768 | 0.732 | 0.221 | 0.680 | 0.638 | 0.672 |

### Notes

- What improved:
- What regressed:
- Next action:
