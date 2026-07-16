#!/usr/bin/env python3
"""Build retrieval chunks from article JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from rag_bot.ingestion import ChunkSettings, build_chunks


DEFAULT_ARTICLES = Path("data/processed/ml-textbook/documents/articles")
DEFAULT_CHUNKS = Path("data/processed/ml-textbook/chunks/d2l-pdf-chunks.jsonl")
DEFAULT_MANIFEST = Path("data/processed/ml-textbook/chunks/manifest.json")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk D2L article documents.")
    parser.add_argument("--articles-dir", type=Path, default=DEFAULT_ARTICLES)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--max-words", type=int, default=900)
    parser.add_argument("--overlap-words", type=int, default=120)
    args = parser.parse_args()

    count = build_chunks(
        articles_dir=args.articles_dir,
        output_jsonl=args.output_jsonl,
        manifest_path=args.manifest,
        settings=ChunkSettings(args.max_words, args.overlap_words),
    )
    print(f"Wrote {count} chunks to {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
