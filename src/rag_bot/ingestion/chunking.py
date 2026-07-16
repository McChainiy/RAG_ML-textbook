"""Turn article JSON files into Qdrant-ready chunk JSONL."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class ChunkSettings:
    max_words: int = 900
    overlap_words: int = 120


def build_chunks(
    *,
    articles_dir: Path,
    output_jsonl: Path,
    manifest_path: Path,
    settings: ChunkSettings = ChunkSettings(),
) -> int:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    chunk_count = 0
    articles = list(read_articles(articles_dir))

    with output_jsonl.open("w", encoding="utf-8") as output:
        for article in articles:
            texts = split_text(article["text"], settings)
            for index, text in enumerate(texts, start=1):
                record = make_chunk(article, text, index, len(texts), settings)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                chunk_count += 1

    write_manifest(manifest_path, articles_dir, output_jsonl, len(articles), chunk_count, settings)
    return chunk_count


def read_articles(articles_dir: Path):
    for path in sorted(articles_dir.glob("*.json")):
        if path.name == "manifest.json":
            continue
        with path.open(encoding="utf-8") as source:
            article = json.load(source)
        if str(article.get("text") or "").strip():
            yield article


def split_text(text: str, settings: ChunkSettings) -> list[str]:
    words = text.split()
    if len(words) <= settings.max_words:
        return [text.strip()]

    step = settings.max_words - settings.overlap_words
    if step <= 0:
        raise ValueError("overlap_words must be smaller than max_words")

    chunks = []
    for start in range(0, len(words), step):
        part = words[start : start + settings.max_words]
        if part:
            chunks.append(" ".join(part))
        if start + settings.max_words >= len(words):
            break
    return chunks


def make_chunk(
    article: dict,
    text: str,
    index: int,
    total: int,
    settings: ChunkSettings,
) -> dict:
    return {
        "chunk_id": f"d2l-chunk-{article['article_id']}-{index:04d}",
        "document_id": article["id"],
        "article_id": article.get("article_id"),
        "title": article.get("title"),
        "section_path": article.get("section_path", []),
        "source_name": article.get("source_name"),
        "source_url": article.get("source_url"),
        "source_file": article.get("source_file"),
        "source_revision": article.get("source_revision"),
        "license": article.get("license"),
        "license_url": article.get("license_url"),
        "page_start": article.get("page_start"),
        "page_end": article.get("page_end"),
        "chunk_index": index,
        "chunk_count": total,
        "text": text,
        "metadata": {
            "word_count": len(text.split()),
            "source_text_hash": (article.get("metadata") or {}).get("text_hash"),
            "max_words": settings.max_words,
            "overlap_words": settings.overlap_words,
        },
    }


def write_manifest(
    path: Path,
    articles_dir: Path,
    output_jsonl: Path,
    article_count: int,
    chunk_count: int,
    settings: ChunkSettings,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "articles_dir": articles_dir.as_posix(),
        "output_jsonl": output_jsonl.as_posix(),
        "article_count": article_count,
        "chunk_count": chunk_count,
        "max_words": settings.max_words,
        "overlap_words": settings.overlap_words,
    }
    with path.open("w", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")
