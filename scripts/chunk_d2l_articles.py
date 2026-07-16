#!/usr/bin/env python3
"""Chunk D2L article documents into retrieval-ready JSONL records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_INPUT_DIR = Path("data/processed/ml-textbook/documents/articles")
DEFAULT_OUTPUT_JSONL = Path("data/processed/ml-textbook/chunks/d2l-pdf-chunks.jsonl")
DEFAULT_MANIFEST = Path("data/processed/ml-textbook/chunks/manifest.json")
DEFAULT_MAX_WORDS = 900
DEFAULT_OVERLAP_WORDS = 120
DEFAULT_MIN_WORDS = 120

WORD_RE = re.compile(r"\S+")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class TextBlock:
    text: str
    kind: str

    @property
    def word_count(self) -> int:
        return count_words(self.text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split article-level D2L documents into retrieval chunks."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    parser.add_argument("--overlap-words", type=int, default=DEFAULT_OVERLAP_WORDS)
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    return parser.parse_args()


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_blank_lines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def article_paths(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.glob("*.json")
        if path.is_file() and path.name != "manifest.json"
    )


def load_article(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def split_blocks(text: str, *, max_words: int) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    current: list[str] = []
    in_code = False

    def flush_text() -> None:
        nonlocal current
        block_text = normalize_blank_lines("\n".join(current))
        if block_text:
            blocks.extend(split_text_paragraphs(block_text))
        current = []

    lines = text.splitlines()
    for line in lines:
        if line.strip().startswith("```"):
            if in_code:
                current.append(line)
                block_text = "\n".join(current).strip()
                if block_text:
                    blocks.append(TextBlock(block_text, "code"))
                current = []
                in_code = False
            else:
                flush_text()
                current = [line]
                in_code = True
            continue

        current.append(line)

    if in_code:
        block_text = "\n".join(current).strip()
        if block_text:
            blocks.append(TextBlock(block_text, "code"))
    else:
        flush_text()

    return split_oversized_blocks(blocks, max_words=max_words)


def split_text_paragraphs(text: str) -> list[TextBlock]:
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    return [TextBlock(paragraph, "text") for paragraph in paragraphs]


def split_oversized_blocks(blocks: list[TextBlock], *, max_words: int) -> list[TextBlock]:
    result: list[TextBlock] = []
    for block in blocks:
        if block.word_count <= max_words:
            result.append(block)
            continue
        if block.kind == "code":
            result.extend(split_code_block(block.text, max_words=max_words))
        else:
            result.extend(split_long_text_block(block.text, max_words=max_words))
    return result


def split_long_text_block(text: str, *, max_words: int) -> list[TextBlock]:
    sentences = [item.strip() for item in SENTENCE_BOUNDARY_RE.split(text) if item.strip()]
    if len(sentences) <= 1:
        return [TextBlock(part, "text") for part in split_words(text, max_words)]

    blocks: list[TextBlock] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        sentence_words = count_words(sentence)
        if current and current_words + sentence_words > max_words:
            blocks.append(TextBlock(" ".join(current).strip(), "text"))
            current = []
            current_words = 0
        current.append(sentence)
        current_words += sentence_words
    if current:
        blocks.append(TextBlock(" ".join(current).strip(), "text"))
    return blocks


def split_code_block(text: str, *, max_words: int) -> list[TextBlock]:
    lines = text.splitlines()
    if len(lines) <= 2:
        return [TextBlock(part, "code") for part in split_words(text, max_words)]

    opening = lines[0]
    closing = lines[-1] if lines[-1].strip().startswith("```") else "```"
    body = lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]

    blocks: list[TextBlock] = []
    current: list[str] = []
    current_words = 0
    for line in body:
        line_words = count_words(line)
        if current and current_words + line_words > max_words:
            blocks.append(TextBlock("\n".join([opening, *current, closing]), "code"))
            current = []
            current_words = 0
        current.append(line)
        current_words += line_words
    if current:
        blocks.append(TextBlock("\n".join([opening, *current, closing]), "code"))
    return blocks


def split_words(text: str, max_words: int) -> list[str]:
    words = WORD_RE.findall(text)
    return [" ".join(words[index : index + max_words]) for index in range(0, len(words), max_words)]


def suffix_words(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    words = WORD_RE.findall(text)
    return " ".join(words[-limit:])


def render_chunk(blocks: list[TextBlock]) -> str:
    return "\n\n".join(block.text.strip() for block in blocks if block.text.strip()).strip()


def split_article_into_chunks(
    article: dict[str, Any],
    *,
    max_words: int,
    overlap_words: int,
    min_words: int,
) -> list[str]:
    text = normalize_blank_lines(str(article.get("text") or ""))
    if not text:
        return []

    blocks = split_blocks(text, max_words=max_words)
    if not blocks:
        return []

    chunks: list[str] = []
    current: list[TextBlock] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        rendered = render_chunk(current)
        if rendered:
            chunks.append(rendered)
        current = []
        current_words = 0

    for block in blocks:
        block_words = block.word_count
        if current and current_words + block_words > max_words:
            if current_words < min_words and chunks:
                previous = chunks.pop()
                chunks.append(f"{previous}\n\n{render_chunk(current)}".strip())
            else:
                flush()
        current.append(block)
        current_words += block_words

    if current:
        flush()

    if overlap_words <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]
    for index in range(1, len(chunks)):
        overlap = suffix_words(chunks[index - 1], overlap_words)
        chunk = chunks[index]
        if overlap:
            chunk = f"{overlap}\n\n{chunk}"
        overlapped.append(chunk)
    return overlapped


def make_chunk_record(
    article: dict[str, Any],
    *,
    chunk_text: str,
    chunk_index: int,
    chunk_count: int,
    max_words: int,
    overlap_words: int,
) -> dict[str, Any]:
    article_id = str(article["article_id"])
    document_id = str(article["id"])
    chunk_id = f"d2l-chunk-{article_id}-{chunk_index:04d}"
    metadata = dict(article.get("metadata") or {})
    source_text_hash = str(metadata.get("text_hash") or text_sha256(str(article.get("text") or "")))
    chunk_hash = text_sha256(chunk_text)

    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "article_id": article_id,
        "title": article.get("title"),
        "major_id": article.get("major_id"),
        "major_title": article.get("major_title"),
        "section_id": article.get("section_id"),
        "section_title": article.get("section_title"),
        "section_path": article.get("section_path") or [],
        "source_name": article.get("source_name"),
        "source_url": article.get("source_url"),
        "source_file": article.get("source_file"),
        "source_type": article.get("source_type"),
        "source_revision": article.get("source_revision"),
        "language": article.get("language"),
        "license": article.get("license"),
        "license_url": article.get("license_url"),
        "code_license_url": article.get("code_license_url"),
        "page_start": article.get("page_start"),
        "page_end": article.get("page_end"),
        "source_pages": article.get("source_pages") or [],
        "chunk_index": chunk_index,
        "chunk_count": chunk_count,
        "text": chunk_text,
        "metadata": {
            "text_hash": chunk_hash,
            "word_count": count_words(chunk_text),
            "source_text_hash": source_text_hash,
            "source_word_count": metadata.get("word_count"),
            "contains_code": "```" in chunk_text,
            "chunking": {
                "max_words": max_words,
                "overlap_words": overlap_words,
                "unit": "word",
                "strategy": "article-boundary paragraph/code-block split",
            },
        },
    }


def write_chunks(
    records: list[dict[str, Any]],
    output_jsonl: Path,
    manifest_path: Path,
    *,
    input_dir: Path,
    max_words: int,
    overlap_words: int,
    min_words: int,
    article_count: int,
    skipped_count: int,
) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": input_dir.as_posix(),
        "output_jsonl": output_jsonl.as_posix(),
        "article_count": article_count,
        "skipped_empty_articles": skipped_count,
        "chunk_count": len(records),
        "max_words": max_words,
        "overlap_words": overlap_words,
        "min_words": min_words,
        "strategy": (
            "preserve article boundaries; split by paragraphs and fenced code blocks; "
            "add word overlap between chunks from the same article"
        ),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")


def validate_args(args: argparse.Namespace) -> None:
    if args.max_words <= 0:
        raise ValueError("--max-words must be positive")
    if args.overlap_words < 0:
        raise ValueError("--overlap-words cannot be negative")
    if args.overlap_words >= args.max_words:
        raise ValueError("--overlap-words must be smaller than --max-words")
    if args.min_words < 0:
        raise ValueError("--min-words cannot be negative")


def main() -> int:
    args = parse_args()
    validate_args(args)
    if not args.input_dir.exists():
        print(f"Missing input directory: {args.input_dir}", file=sys.stderr)
        return 1

    records: list[dict[str, Any]] = []
    skipped = 0
    paths = article_paths(args.input_dir)
    for path in paths:
        article = load_article(path)
        chunks = split_article_into_chunks(
            article,
            max_words=args.max_words,
            overlap_words=args.overlap_words,
            min_words=args.min_words,
        )
        if not chunks:
            skipped += 1
            continue
        for index, chunk_text in enumerate(chunks, start=1):
            records.append(
                make_chunk_record(
                    article,
                    chunk_text=chunk_text,
                    chunk_index=index,
                    chunk_count=len(chunks),
                    max_words=args.max_words,
                    overlap_words=args.overlap_words,
                )
            )

    write_chunks(
        records,
        args.output_jsonl,
        args.manifest,
        input_dir=args.input_dir,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
        min_words=args.min_words,
        article_count=len(paths),
        skipped_count=skipped,
    )
    print(
        f"Wrote {len(records)} chunks from {len(paths) - skipped} articles to {args.output_jsonl}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
