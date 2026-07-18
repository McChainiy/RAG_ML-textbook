<div align="center">

# D2L RAG Study Assistant

Hybrid retrieval and citation-grounded answers over the
[Dive into Deep Learning](https://d2l.ai/) textbook.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_search-DC244C)
![OpenAI](https://img.shields.io/badge/OpenAI-Embeddings_%2B_LLM-412991?logo=openai&logoColor=white)
![uv](https://img.shields.io/badge/uv-reproducible_env-DE5FE9)

</div>

The project turns a machine learning textbook PDF into article documents and
retrieval chunks, indexes them in Qdrant, and answers questions from a terminal.
Every answer is grounded in retrieved context and includes the cited article,
chunk identifier, and source URL.

## Demo

<!--
Record the terminal demo, save it as docs/assets/demo.gif, then uncomment:

<p align="center">
  <img src="docs/assets/demo.gif" alt="D2L RAG terminal demo" width="900">
</p>
-->

> Demo slot: add `docs/assets/demo.gif` and uncomment the block above.

## What Is Implemented

- PDF-to-article ingestion with source hashes and D2L license metadata.
- Article-aware chunking that never mixes content from different articles.
- OpenAI dense embeddings stored in a local Qdrant collection.
- FastEmbed BM25 sparse vectors for titles, section paths, and chunk text.
- Three retrieval channels: dense similarity, exact article number, and BM25
  title matching.
- Weighted Reciprocal Rank Fusion (RRF) that returns one ranked chunk list.
- Compiled LangGraph workflow with explicit retrieval, generation, finalization,
  and fallback nodes.
- Grounded answer generation with validated chunk citations.
- Cached retrieval evaluation with Hit, Recall, Precision, MRR, MAP, and nDCG.

## Architecture

```mermaid
flowchart LR
    PDF["D2L PDF"] --> PARSE["Article parser"]
    PARSE --> DOCS["Article JSON"]
    DOCS --> CHUNKS["Chunk JSONL"]
    CHUNKS --> DENSE["OpenAI embeddings"]
    CHUNKS --> SPARSE["FastEmbed BM25"]
    DENSE --> QDRANT[("Qdrant")]
    SPARSE --> QDRANT

    QUESTION["Question"] --> RETRIEVE["retrieve node"]
    RETRIEVE --> ARTICLE["Article ID match"]
    RETRIEVE --> TITLE["Title BM25"]
    RETRIEVE --> VECTOR["Dense search"]
    ARTICLE --> RRF["Weighted RRF"]
    TITLE --> RRF
    VECTOR --> RRF
    RRF --> CONTEXT{"Chunks found?"}
    CONTEXT -- Yes --> GENERATE["generate_answer node"]
    CONTEXT -- No --> FALLBACK["no_answer node"]
    GENERATE --> GROUNDED{"Grounded answer?"}
    GROUNDED -- Yes --> FINALIZE["finalize_answer node"]
    GROUNDED -- No --> FALLBACK
    FINALIZE --> ANSWER["Answer + sources"]
    FALLBACK --> EMPTY["Knowledge-base fallback"]
```

The runtime does not re-index data. Indexing is an explicit offline step; the
chat command only embeds the current question, retrieves existing points, and
calls the answer model. The compiled graph skips the LLM entirely when retrieval
returns no chunks.

## Quick Start

Requirements:

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- an OpenAI API key
- a local copy of the D2L PDF

Install the locked environment and create local configuration:

```bash
uv sync --frozen
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then place the source PDF at:

```text
data/raw/ml-textbook/d2l-en-mxnet.pdf
```

Build the local artifacts and indexes:

```bash
uv run python scripts/pdf_to_articles_chunks.py --overwrite
uv run python scripts/index_chunks_qdrant.py --recreate
uv run python scripts/index_bm25_qdrant.py
```

The dense indexing command calls the OpenAI embeddings API. The BM25 command is
local and updates the existing points without recomputing dense embeddings.

Start the assistant:

```bash
uv run python scripts/chat_d2l.py
```

Example questions:

```text
What is dropout and why does it help with overfitting?
What is computer vision?
What is article 12.5.1 about?
```

## Retrieval

The retriever deliberately keeps the three search paths separate:

| Channel | Scope | Purpose | RRF weight |
|---|---|---|---:|
| Exact article ID | Article | Handles references such as `12.5.1`, `12-5-1`, or `12 5 1` | 3.0 |
| Title BM25 | Article | Rewards lexical matches with article titles | 2.0 |
| Dense search | Chunk | Finds semantically related passages | 1.0 |

Title results are grouped by `article_id`. Their rank boosts relevant chunks
from the same article instead of filling the final context with duplicate title
matches. Raw cosine and BM25 scores are never added directly; RRF combines the
channel ranks into one final score.

## Evaluation

Query embeddings are cached once, so retrieval experiments do not repeatedly
call the embeddings API:

```bash
uv run python eval/embed_queries.py
uv run python eval/run_retrieval_eval.py
```

Current retrieval-only benchmark (`top_k=5`):

| Retrieval | Split | Hit@5 | Recall@5 | Precision@5 | MRR@5 | MAP@5 | nDCG@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense baseline | Dev | 0.777 | 0.677 | 0.180 | 0.583 | 0.510 | 0.573 |
| Hybrid RRF | Dev | **0.982** | **0.949** | **0.263** | **0.868** | **0.830** | **0.872** |
| Dense baseline | Test | 0.679 | 0.583 | 0.168 | 0.444 | 0.390 | 0.455 |
| Hybrid RRF | Test | **0.768** | **0.732** | **0.221** | **0.680** | **0.638** | **0.672** |

These splits were selected from a synthetic question pool. They are useful for
retrieval regression testing, but they are not a substitute for a manually
reviewed gold test set. Experiment details are recorded in
[`eval/retrieval_reports/reports_history.md`](eval/retrieval_reports/reports_history.md).

## Project Layout

```text
src/rag_bot/
  ingestion/       article chunking
  retrieval/       Qdrant searches and RRF
  graph/           LangGraph nodes and conditional routing
  llm/             OpenAI embeddings and answers
  interfaces/      terminal interface
scripts/           ingestion, indexing, preview, and chat commands
eval/              questions, cached embeddings, metrics, and reports
tests/             behavior-focused unit tests
data/              local source, processed, and vector artifacts (ignored)
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | required | OpenAI API key |
| `LLM_MODEL` | `gpt-4o-mini` | Answer generation model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Dense embedding model |
| `VECTOR_STORE_PATH` | `data/vector/qdrant` | Embedded Qdrant path |
| `VECTOR_STORE_COLLECTION` | `rag_ml_textbook` | Qdrant collection |
| `QDRANT_URL` | empty | Optional Qdrant server URL |
| `QDRANT_API_KEY` | empty | Optional Qdrant server key |

Embedded Qdrant permits one process to open its storage directory at a time.
Stop the chat process before running indexing or evaluation commands.

## Tests

```bash
uv run python -m unittest discover -s tests
```

The test suite covers parsing, chunking, metadata preservation, exact article
matching, BM25 grouping, RRF behavior, prompt output parsing, graph fallback,
and evaluation metrics.

## Data and Attribution

The textbook PDF, processed documents, and local Qdrant storage are not part of
the repository. Obtain the source from the official
[D2L website](https://d2l.ai/) or
[D2L repository](https://github.com/d2l-ai/d2l-en).

Dive into Deep Learning text is published under
[CC BY-SA 4.0](https://github.com/d2l-ai/d2l-en/blob/master/LICENSE). Sample
code has separate license terms described in the
[D2L sample code license](https://github.com/d2l-ai/d2l-en/blob/master/LICENSE-SAMPLECODE).
The ingestion pipeline preserves these source and license URLs in generated
documents and chunks.
