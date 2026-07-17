# Retrieval Evaluation

This folder evaluates retrieval only. It does not call the chat LLM.

The flow is intentionally split into two commands so query embeddings are paid
for once and reused across metric runs.

## 1. Cache Query Embeddings

```bash
uv run python eval/embed_queries.py
```

This reads `eval/questions.jsonl` and writes `eval/query_embeddings.jsonl`.
If an embedding already exists for the same `id`, it is reused.

## 2. Run Retrieval Metrics

```bash
uv run python eval/run_retrieval_eval.py
```

This reads cached query embeddings, searches the existing Qdrant collection, and
prints ranking metrics:

- `hit@k`: at least one relevant article appears in top-k;
- `recall@k`: share of expected relevant articles found in top-k;
- `precision@k`: share of top-k results that are relevant;
- `mrr@k`: reciprocal rank of the first relevant result;
- `map@k`: mean average precision at k;
- `ndcg@k`: ranking quality with higher weight for earlier relevant results.

Relevance is judged by `article_id`, not `chunk_id`, so the evaluation remains
stable if the chunk boundaries change.
