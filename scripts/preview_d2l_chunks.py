#!/usr/bin/env python3
"""Print a small preview of generated D2L retrieval chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections.abc import Iterator
from typing import Any


DEFAULT_CHUNKS_JSONL = Path("data/processed/ml-textbook/chunks/d2l-pdf-chunks.jsonl")
DEFAULT_LIMIT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview D2L chunk texts.")
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS_JSONL)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    return parser.parse_args()


def iter_chunks(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def print_chunk(chunk: dict[str, Any], ordinal: int) -> None:
    chunk_id = chunk.get("chunk_id", "<missing chunk_id>")
    article_id = chunk.get("article_id", "<missing article_id>")
    title = chunk.get("title") or "<missing title>"
    text = chunk.get("text") or ""

    print("=" * 88)
    print(f"#{ordinal}")
    print(f"article_id: {article_id}")
    print(f"chunk_id: {chunk_id}")
    print(f"title: {title}")
    print("text:")
    print(text)


def main() -> int:
    args = parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be at least 1")
    if not args.chunks_jsonl.exists():
        raise FileNotFoundError(f"Chunks JSONL not found: {args.chunks_jsonl}")

    for ordinal, chunk in enumerate(iter_chunks(args.chunks_jsonl), start=1):
        print_chunk(chunk, ordinal)
        if ordinal >= args.limit:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
