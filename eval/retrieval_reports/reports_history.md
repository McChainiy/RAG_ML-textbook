# Retrieval Experiment History

All experiments use the same selected synthetic dev/test splits, cached
`text-embedding-3-small` query embeddings, and `top_k=5`. Ranking relevance is
defined at article level. Unanswerable queries are reported separately and are
excluded from ranking metrics.

## Results

| Experiment | Split | Answerable | Skipped | Hit@5 | Recall@5 | Precision@5 | MRR@5 | MAP@5 | nDCG@5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense baseline | Dev | 112 | 16 | 0.777 | 0.677 | 0.180 | 0.583 | 0.510 | 0.573 |
| Dense baseline | Test | 56 | 8 | 0.679 | 0.583 | 0.168 | 0.444 | 0.390 | 0.455 |
| Hybrid RRF | Dev | 112 | 16 | **0.982** | **0.949** | **0.263** | **0.868** | **0.830** | **0.872** |
| Hybrid RRF | Test | 56 | 8 | **0.768** | **0.732** | **0.221** | **0.680** | **0.638** | **0.672** |

## 2026-07-17: Dense Baseline

**Configuration**

- OpenAI `text-embedding-3-small` query and chunk embeddings
- cosine similarity in Qdrant
- minimum dense score `0.2`
- no lexical or metadata retrieval

**Conclusion**

Dense retrieval usually found a relevant article, but ranking quality was weak.
The test MRR@5 of `0.444` shows that the first relevant article was often below
rank one.

## 2026-07-18: Hybrid RRF

**Change**

- Added flexible article ID matching for forms such as `12.5.1`, `12-5-1`, and
  `12 5 1`.
- Added FastEmbed BM25 sparse vectors for title, section path, and chunk text.
- Added title BM25 retrieval grouped by article.
- Combined exact article, title BM25, and dense rankings with weighted RRF.
- RRF weights: article ID `3.0`, title `2.0`, dense `1.0`; `RRF_K=60`.

**Conclusion**

Hybrid retrieval improved every tracked metric. On test, MRR@5 increased from
`0.444` to `0.680`, while Recall@5 increased from `0.583` to `0.732`. The smaller
test gain relative to dev indicates that future changes should focus on
generalization and hard-query analysis rather than further tuning against dev.

## Experiment Template

Copy this section for the next retrieval change:

```markdown
## YYYY-MM-DD: Experiment Name

**Hypothesis**

One falsifiable sentence describing the expected improvement.

**Change**

- Index/chunking/retrieval/model changes
- Exact parameter values
- Dataset and commit reference

**Metrics**

| Split | Hit@5 | Recall@5 | Precision@5 | MRR@5 | MAP@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| Dev | | | | | | |
| Test | | | | | | |

**Conclusion**

What improved, what regressed, and what to try next.
```
