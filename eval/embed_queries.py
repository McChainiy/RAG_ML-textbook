#!/usr/bin/env python3
"""Embed eval questions once and cache them as JSONL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


QUESTIONS = Path("eval/questions/questions_dev.jsonl")
OUTPUT = Path("eval/query_embeddings/query_embeddings_dev.jsonl")
MODEL = "text-embedding-3-small"


def main() -> int:
    load_dotenv()
    args = parse_args()
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing API_KEY or OPENAI_API_KEY in environment or .env")

    questions = read_jsonl(args.questions)
    cached = {item["id"]: item for item in read_jsonl(args.output)}
    missing = [item for item in questions if item["id"] not in cached]

    if missing:
        client = OpenAI(api_key=api_key)
        for batch in batches(missing, args.batch_size):
            texts = [item["question"] for item in batch]
            response = client.embeddings.create(model=args.model, input=texts)
            for question, embedding in zip(batch, response.data, strict=True):
                cached[question["id"]] = {
                    **question,
                    "embedding_model": args.model,
                    "embedding": list(embedding.embedding),
                }
            print(f"Embedded {len(cached)}/{len(questions)} questions")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for question in questions:
            output.write(json.dumps(cached[question["id"]], ensure_ascii=False) + "\n")

    print(f"Wrote {len(questions)} cached embeddings to {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache eval query embeddings.")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", MODEL))
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def batches(items: list[dict], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


if __name__ == "__main__":
    raise SystemExit(main())
