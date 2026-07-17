#!/usr/bin/env python3
"""Build article documents and chunks directly from the D2L PDF."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


DEFAULT_PDF = Path("data/raw/ml-textbook/d2l-en-mxnet.pdf")
DEFAULT_ARTICLES_DIR = Path("data/processed/ml-textbook/documents/articles")
DEFAULT_CHUNKS_JSONL = Path("data/processed/ml-textbook/chunks/d2l-pdf-chunks.jsonl")

SOURCE_NAME = "Dive into Deep Learning"
SOURCE_URL = "https://github.com/d2l-ai/d2l-en"
LICENSE = "CC BY-SA 4.0"
LICENSE_URL = "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE"
CODE_LICENSE_URL = "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE-SAMPLECODE"

ARTICLE_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?P<id>(?:\d+|[A-Z])\.\d+\.\d+)\s+(?P<title>.+?)\s*$"
)
SECTION_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?P<id>(?:\d+|[A-Z])\.\d+)\s+(?P<title>.+?)\s*$"
)
MAJOR_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?P<id>(?:\d+|[A-Z]))\s+(?P<title>.+?)\s*$"
)
STOP_RE = re.compile(r"^(?:#{1,6}\s*)?(?:References|Index)\s*$", re.IGNORECASE)
TOC_RE = re.compile(
    r"^(?P<id>(?:\d+|[A-Z])(?:\.\d+){0,2})\s+(?P<title>.+?)\s+"
    r"(?:[ivxlcdm]+|\d+)$",
    re.IGNORECASE,
)
NOISE_RE = re.compile(r"^[!*.+=\-_/\\|()[\]{}<>:;, •·]{1,6}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build D2L articles and chunks from PDF."
    )
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--articles-dir", type=Path, default=DEFAULT_ARTICLES_DIR)
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS_JSONL)
    parser.add_argument("--max-words", type=int, default=900)
    parser.add_argument("--overlap-words", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prepare_outputs(args.articles_dir, args.chunks_jsonl, args.overwrite)

    source_revision = f"pdf_sha256:{file_sha256(args.pdf)}"
    source_file = project_path(args.pdf)
    lines = read_pdf_lines(args.pdf)
    articles = build_articles(
        lines,
        source_revision=source_revision,
        source_file=source_file,
    )

    write_articles(articles, args.articles_dir)
    chunk_count = write_chunks(
        articles,
        args.chunks_jsonl,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
    )

    print(f"Wrote {len(articles)} article documents to {args.articles_dir}")
    print(f"Wrote {chunk_count} chunks to {args.chunks_jsonl}")
    return 0


def read_pdf_lines(pdf_path: Path) -> list[str]:
    import pdfplumber

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF does not exist: {pdf_path}")

    lines: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for sheet in pdf.pages:
            body = sheet.crop((0, 58, sheet.width, sheet.height - 42))
            text = body.extract_text(x_tolerance=1, y_tolerance=3) or ""
            lines.extend(clean_lines(text.splitlines()))
    return lines


def clean_lines(lines: list[str]) -> list[str]:
    cleaned = []
    for line in lines:
        text = normalize_text(line)
        if not text:
            continue
        if text == SOURCE_NAME or text.isdigit() or NOISE_RE.fullmatch(text):
            continue
        cleaned.append(text)
    return cleaned


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:?!%)}\]])", r"\1", text)
    text = re.sub(r"([({\[])\s+", r"\1", text)
    return text


def build_articles(
    lines: list[str],
    *,
    source_revision: str,
    source_file: str,
) -> list[dict[str, Any]]:
    start = body_start(lines)
    toc_titles = read_toc_titles(lines[:start])
    return split_articles(
        lines[start:],
        toc_titles=toc_titles,
        source_revision=source_revision,
        source_file=source_file,
    )


def body_start(lines: list[str]) -> int:
    matches = [
        index
        for index, line in enumerate(lines)
        if normalize_title(line) == "1 introduction"
    ]
    if len(matches) >= 2:
        return matches[1]
    if matches:
        return matches[0]
    return 0


def read_toc_titles(lines: list[str]) -> dict[str, str]:
    titles = {}
    for line in lines:
        match = TOC_RE.match(line)
        if match:
            titles[match.group("id")] = clean_toc_title(match.group("title"))
    return titles


def split_articles(
    lines: list[str],
    *,
    toc_titles: dict[str, str],
    source_revision: str,
    source_file: str,
) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    major_id: str | None = None
    major_title: str | None = None
    section_titles: dict[str, str] = {}

    def finish_current() -> None:
        nonlocal current
        if current and current["lines"]:
            articles.append(to_article_record(current))
        current = None

    for line in lines:
        if STOP_RE.match(line):
            break

        article_match = ARTICLE_RE.match(line)
        if article_match and heading_matches_toc(article_match, toc_titles):
            finish_current()
            article_id = article_match.group("id")
            section_id = ".".join(article_id.split(".")[:2])
            title = toc_titles.get(article_id, article_match.group("title"))
            current = new_article(
                article_id=article_id,
                title=title,
                major_id=article_id.split(".")[0],
                major_title=major_title,
                section_id=section_id,
                section_title=section_titles.get(section_id, ""),
                source_revision=source_revision,
                source_file=source_file,
            )
            continue

        section_match = SECTION_RE.match(line)
        if section_match and heading_matches_toc(section_match, toc_titles):
            finish_current()
            section_id = section_match.group("id")
            section_title = toc_titles.get(section_id, section_match.group("title"))
            section_titles[section_id] = section_title
            major_id = section_id.split(".")[0]
            current = new_article(
                article_id=f"{section_id}.0",
                title=section_title,
                major_id=major_id,
                major_title=major_title,
                section_id=section_id,
                section_title=section_title,
                source_revision=source_revision,
                source_file=source_file,
            )
            continue

        major_match = MAJOR_RE.match(line)
        if (
            major_match
            and not (
                major_match.group("id").isalpha()
                and major_match.group("id") not in toc_titles
            )
            and heading_matches_toc(major_match, toc_titles)
        ):
            finish_current()
            major_id = major_match.group("id")
            major_title = toc_titles.get(major_id, major_match.group("title"))
            continue

        if current is not None:
            current["lines"].append(line)

    finish_current()
    return articles


def new_article(
    *,
    article_id: str,
    title: str,
    major_id: str,
    major_title: str | None,
    section_id: str,
    section_title: str,
    source_revision: str,
    source_file: str,
) -> dict[str, Any]:
    return {
        "article_id": article_id,
        "title": title,
        "major_id": major_id,
        "major_title": major_title,
        "section_id": section_id,
        "section_title": section_title,
        "source_revision": source_revision,
        "source_file": source_file,
        "lines": [],
    }


def to_article_record(article: dict[str, Any]) -> dict[str, Any]:
    text = "\n".join(article["lines"]).strip()
    text_hash = sha256_text(text)
    section_path = [
        item
        for item in (
            titled(article["major_id"], article["major_title"]),
            titled(article["section_id"], article["section_title"]),
            titled(article["article_id"], article["title"]),
        )
        if item
    ]
    filename = f"{article['article_id']}-{slugify(article['title'])}.json"

    return {
        "id": f"d2l-article-{article['article_id']}",
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "source_file": article["source_file"],
        "source_type": "pdf_article",
        "source_revision": article["source_revision"],
        "title": article["title"],
        "article_id": article["article_id"],
        "major_id": article["major_id"],
        "major_title": article["major_title"],
        "section_id": article["section_id"],
        "section_title": article["section_title"],
        "section_path": section_path,
        "language": "en",
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "code_license_url": CODE_LICENSE_URL,
        "text": text,
        "metadata": {
            "output_file": filename,
            "contains_code": looks_like_code(text),
            "text_hash": text_hash,
            "word_count": len(text.split()),
        },
    }


def write_articles(articles: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for article in articles:
        path = output_dir / article["metadata"]["output_file"]
        with path.open("w", encoding="utf-8") as output:
            json.dump(article, output, ensure_ascii=False, indent=2)
            output.write("\n")


def write_chunks(
    articles: list[dict[str, Any]],
    chunks_jsonl: Path,
    *,
    max_words: int,
    overlap_words: int,
) -> int:
    chunks_jsonl.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with chunks_jsonl.open("w", encoding="utf-8") as output:
        for article in articles:
            texts = split_text(
                article["text"],
                max_words=max_words,
                overlap_words=overlap_words,
            )
            for index, text in enumerate(texts, start=1):
                chunk = make_chunk(
                    article,
                    text,
                    index,
                    len(texts),
                    max_words,
                    overlap_words,
                )
                output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                count += 1
    return count


def split_text(text: str, *, max_words: int, overlap_words: int) -> list[str]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []

    chunks = []
    step = max_words - overlap_words
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def make_chunk(
    article: dict[str, Any],
    text: str,
    index: int,
    total: int,
    max_words: int,
    overlap_words: int,
) -> dict[str, Any]:
    metadata = article.get("metadata") or {}
    return {
        "chunk_id": f"d2l-chunk-{article['article_id']}-{index:04d}",
        "document_id": article["id"],
        "article_id": article["article_id"],
        "title": article["title"],
        "major_id": article.get("major_id"),
        "major_title": article.get("major_title"),
        "section_id": article.get("section_id"),
        "section_title": article.get("section_title"),
        "section_path": article.get("section_path", []),
        "source_name": article.get("source_name"),
        "source_url": article.get("source_url"),
        "source_file": article.get("source_file"),
        "source_type": article.get("source_type"),
        "source_revision": article.get("source_revision"),
        "language": article.get("language"),
        "license": article.get("license"),
        "license_url": article.get("license_url"),
        "code_license_url": article.get("code_license_url"),
        "chunk_index": index,
        "chunk_count": total,
        "text": text,
        "metadata": {
            "text_hash": sha256_text(text),
            "word_count": len(text.split()),
            "source_text_hash": metadata.get("text_hash"),
            "source_word_count": metadata.get("word_count"),
            "contains_code": metadata.get("contains_code", False),
            "chunking": {
                "max_words": max_words,
                "overlap_words": overlap_words,
                "unit": "word",
                "strategy": "article-boundary word-window split",
            },
        },
    }


def prepare_outputs(articles_dir: Path, chunks_jsonl: Path, overwrite: bool) -> None:
    existing_articles = list(articles_dir.glob("*.json")) if articles_dir.exists() else []
    existing = existing_articles + ([chunks_jsonl] if chunks_jsonl.exists() else [])
    if existing and not overwrite:
        raise FileExistsError(
            "Output files already exist. Pass --overwrite to replace article JSON files "
            f"in {articles_dir} and {chunks_jsonl}."
        )

    articles_dir.mkdir(parents=True, exist_ok=True)
    chunks_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for path in existing_articles:
            path.unlink()
        if chunks_jsonl.exists():
            chunks_jsonl.unlink()


def heading_matches_toc(match: re.Match[str], toc_titles: dict[str, str]) -> bool:
    identifier = match.group("id")
    expected = toc_titles.get(identifier)
    if not expected:
        return True

    actual = normalize_title(match.group("title"))
    expected_normalized = normalize_title(expected)
    return (
        actual == expected_normalized
        or actual.startswith(expected_normalized)
        or expected_normalized.startswith(actual)
    )


def clean_toc_title(title: str) -> str:
    return re.sub(r"\.{2,}", " ", title).strip()


def normalize_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", ascii_value).strip()


def titled(identifier: str | None, title: str | None) -> str | None:
    if not identifier:
        return None
    return f"{identifier} {title}" if title else identifier


def slugify(value: str, max_length: int = 72) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_value).strip("-").lower()
    return slug[:max_length].strip("-") or "article"


def looks_like_code(text: str) -> bool:
    return bool(re.search(r"(^|\n)(from |import |def |class |for |if |with |\w+\s*=)", text))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
