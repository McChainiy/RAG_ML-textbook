# Retrieval Evaluation

This directory measures retrieval quality without calling the answer LLM. Query
embeddings are cached in JSONL files and reused across experiments, so only new
questions require an OpenAI embeddings request.

## Dataset

The checked-in evaluation set contains two fixed splits:

| Split | Total | Answerable | Unanswerable | Purpose |
|---|---:|---:|---:|---|
| Dev | 128 | 112 | 16 | Tune retrieval and RRF weights |
| Test | 64 | 56 | 8 | Final comparison after tuning |

Both splits were selected from a synthetic pool and have
`review_status: synthetic_selected`. They are useful for regression checks, but
should not be described as a human-reviewed gold benchmark.

Rebuild the balanced splits from the synthetic pool with:

```bash
uv run python eval/select_eval_splits.py
```

## Cache Embeddings

The default command embeds the dev questions. Existing records with the same
question ID are reused:

```bash
uv run python eval/embed_queries.py
```

Cache the test split separately:

```bash
uv run python eval/embed_queries.py \
  --questions eval/questions/questions_test.jsonl \
  --output eval/query_embeddings/query_embeddings_test.jsonl
```

## Run Metrics

The evaluator calls the same `QdrantRetriever` used by the terminal app. It
therefore includes dense search, exact article matching, title BM25, and
weighted RRF:

```bash
uv run python eval/run_retrieval_eval.py
```

Evaluate the fixed test split with:

```bash
uv run python eval/run_retrieval_eval.py \
  --embeddings eval/query_embeddings/query_embeddings_test.jsonl \
  --output eval/retrieval_reports/retrieval_report_test.json
```

Relevance is measured by `article_id`, so chunk boundary changes do not
invalidate the labels. Queries without `relevant_article_ids` test answerability
but are skipped by ranking metrics because they have no relevant target.

| Metric | Meaning |
|---|---|
| Hit@k | At least one relevant article appears in the first `k` results |
| Recall@k | Fraction of expected articles retrieved |
| Precision@k | Fraction of retrieved results that are relevant |
| MRR@k | Reciprocal rank of the first relevant result |
| MAP@k | Average precision across all relevant results |
| nDCG@k | Ranking quality with more credit for early relevant results |

Tune only against dev. Run test after choosing the final configuration, then
record both results in
[`retrieval_reports/reports_history.md`](retrieval_reports/reports_history.md).

## Generate Synthetic Candidates

`generate_synthetic_questions.py` reads the source PDF and creates a broader
candidate pool balanced by question type, difficulty, scope, topic, and
answerability:

```bash
uv run python eval/generate_synthetic_questions.py
```

This command requires `pdfplumber`, the same PDF parser used by the ingestion
pipeline.
