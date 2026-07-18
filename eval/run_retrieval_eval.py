#!/usr/bin/env python3
"""Run retrieval-only evaluation against the existing Qdrant index."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_bot.retrieval import QdrantRetriever


EMBEDDINGS = Path("eval/query_embeddings/query_embeddings_dev.jsonl")
QDRANT_PATH = Path("data/vector/qdrant")
COLLECTION = "rag_ml_textbook"
REPORT = Path("eval/retrieval_reports/retrieval_report_dev.json")


def main() -> int:
    args = parse_args()
    queries = read_jsonl(args.embeddings)
    if not queries:
        raise RuntimeError(f"No cached embeddings found in {args.embeddings}")

    retriever = QdrantRetriever(
        embedder=CachedEmbedder(queries),
        collection=args.collection,
        path=args.qdrant_path,
        top_k=args.top_k,
        min_score=args.min_score,
    )
    rows = []
    skipped = 0
    try:
        for query in queries:
            expected = set(query.get("relevant_article_ids") or [])
            if not expected:
                skipped += 1
                continue

            chunks = retriever.search(query["question"])
            ranked_article_ids = unique_articles(
                [chunk.article_id for chunk in chunks]
            )
            row = score_query(expected, ranked_article_ids, args.top_k)
            rows.append({"id": query["id"], "question": query["question"], **row})
    finally:
        retriever.client.close()

    if not rows:
        raise RuntimeError("No answerable eval queries found")

    print_report(rows, args.top_k, skipped)
    if args.output:
        write_json(args.output, {"top_k": args.top_k, "queries": rows})
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qdrant retrieval metrics.")
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS)
    parser.add_argument("--qdrant-path", type=Path, default=QDRANT_PATH)
    parser.add_argument("--collection", default=COLLECTION)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=REPORT)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


class CachedEmbedder:
    def __init__(self, queries: list[dict]) -> None:
        self.embeddings = {
            query["question"]: query["embedding"]
            for query in queries
        }

    def embed(self, question: str) -> list[float]:
        return self.embeddings[question]


def unique_articles(article_ids: list[str | None]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in article_ids:
        if item is None or item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def score_query(expected: set[str], ranked: list[str | None], top_k: int) -> dict:
    relevant_at_k = [item in expected for item in ranked[:top_k]]
    found = {item for item in ranked[:top_k] if item in expected}
    first_rank = next((index + 1 for index, ok in enumerate(relevant_at_k) if ok), None)

    return {
        "hit": 1.0 if first_rank else 0.0,
        "recall": len(found) / len(expected),
        "precision": sum(relevant_at_k) / top_k,
        "mrr": 1 / first_rank if first_rank else 0.0,
        "ap": average_precision(relevant_at_k, len(expected)),
        "ndcg": ndcg(relevant_at_k, len(expected)),
        "expected_article_ids": sorted(expected),
        "retrieved_article_ids": [item for item in ranked[:top_k] if item],
    }


def average_precision(relevant_at_k: list[bool], relevant_count: int) -> float:
    score = 0.0
    hits = 0
    for index, relevant in enumerate(relevant_at_k, start=1):
        if relevant:
            hits += 1
            score += hits / index
    return score / relevant_count


def ndcg(relevant_at_k: list[bool], relevant_count: int) -> float:
    dcg = sum(1 / math.log2(index + 1) for index, ok in enumerate(relevant_at_k, 1) if ok)
    ideal_hits = min(relevant_count, len(relevant_at_k))
    ideal = sum(1 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0


def print_report(rows: list[dict], top_k: int, skipped: int = 0) -> None:
    print(f"Queries: {len(rows)}")
    if skipped:
        print(f"Skipped unanswerable queries: {skipped}")
    print(f"hit@{top_k}:       {mean(row['hit'] for row in rows):.3f}")
    print(f"recall@{top_k}:    {mean(row['recall'] for row in rows):.3f}")
    print(f"precision@{top_k}: {mean(row['precision'] for row in rows):.3f}")
    print(f"mrr@{top_k}:       {mean(row['mrr'] for row in rows):.3f}")
    print(f"map@{top_k}:       {mean(row['ap'] for row in rows):.3f}")
    print(f"ndcg@{top_k}:      {mean(row['ndcg'] for row in rows):.3f}")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
