# Retrieval Evaluation

This folder evaluates retrieval only. It does not call the chat LLM.

The flow is intentionally split into two commands so query embeddings are paid
for once and reused across metric runs.

## 1. Cache Query Embeddings

```bash
uv run python eval/embed_queries.py
```

By default this reads `eval/questions/questions_dev.jsonl` and writes
`eval/query_embeddings/query_embeddings_dev.jsonl`.
If an embedding already exists for the same `id`, it is reused.

## Synthetic Dataset

To generate a larger synthetic candidate dataset from the source PDF table of
contents:

```bash
python eval/generate_synthetic_questions.py
```

This writes `eval/questions_synthetic.jsonl`. The file is intentionally marked
as synthetic: use it as a broad dev benchmark, then manually review a smaller
subset before treating it as gold test data.

The generator reads the PDF with `pdfplumber`. To run it through `uv run`,
`pdfplumber` should be added to `pyproject.toml` and `uv.lock`; this repository
does not add that dependency automatically.

The generated dataset is balanced by:

- `question_type`: definition, explanation, procedure, application,
  formula_concept, comparison, multi_hop, negative;
- `difficulty`: easy, medium, hard;
- `scope`: single_article, neighboring_articles, section, out_of_scope;
- `topic`: chapter title from the PDF table of contents.

To cache embeddings for this dataset:

```bash
uv run python eval/embed_queries.py \
  --questions eval/questions/questions_synthetic.jsonl \
  --output eval/query_embeddings/query_embeddings_synthetic.jsonl
```

To select smaller balanced dev/test subsets from the synthetic pool:

```bash
uv run python eval/select_eval_splits.py
```

This writes:

- `eval/questions_dev.jsonl`: 128 rows, 16 per question type;
- `eval/questions_test.jsonl`: 64 rows, 8 per question type.

Both files keep the same proportions by answerability, difficulty, and scope.
Rows are marked with `review_status: synthetic_selected`, not as manually
reviewed gold data.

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

For the synthetic dataset:

```bash
uv run python eval/run_retrieval_eval.py \
  --embeddings eval/query_embeddings/query_embeddings_synthetic.jsonl \
  --output eval/retrieval_reports/retrieval_report_synthetic.json
```

Records with empty `relevant_article_ids` are negative/unanswerable examples.
They are skipped by ranking metrics such as MRR and MAP, because those metrics
require at least one expected relevant article.

For the selected dev split, use:

```bash
uv run python eval/embed_queries.py \
  --questions eval/questions/questions_dev.jsonl \
  --output eval/query_embeddings/query_embeddings_dev.jsonl

uv run python eval/run_retrieval_eval.py \
  --embeddings eval/query_embeddings/query_embeddings_dev.jsonl \
  --output eval/retrieval_reports/retrieval_report_dev.json
```

Use `eval/questions_test.jsonl` the same way, but keep it fixed while tuning
retrieval.
