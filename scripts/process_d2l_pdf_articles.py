"""Split cleaned D2L PDF pages into section/article document files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from process_d2l_pdf_pages import (
    CODE_LICENSE_URL,
    DEFAULT_INPUT_PDF,
    DEFAULT_OUTPUT_JSONL,
    LICENSE,
    LICENSE_URL,
    SOURCE_NAME,
    SOURCE_URL,
    convert_pdf,
)


DEFAULT_OUTPUT_DIR = Path("data/processed/ml-textbook/documents/articles")
ARTICLE_HEADING_RE = re.compile(
    r"^#{1,6}\s+(?P<id>(?:\d+|[A-Z])\.\d+\.\d+)\s+(?P<title>.+?)\s*$"
)
SECTION_HEADING_RE = re.compile(
    r"^#{1,6}\s+(?P<id>(?:\d+|[A-Z])\.\d+)\s+(?P<title>.+?)\s*$"
)
MAJOR_HEADING_RE = re.compile(
    r"^#{1,6}\s+(?P<id>(?:\d+|[A-Z]))\s+(?P<title>.+?)\s*$"
)
STOP_HEADING_RE = re.compile(r"^#\s+(?:References|Index)\s*$", re.IGNORECASE)
TOC_ENTRY_RE = re.compile(
    r"^(?P<id>(?:\d+|[A-Z])(?:\.\d+){0,2})\s+(?P<title>.+?)\s+"
    r"(?:[ivxlcdm]+|\d+)$",
    re.IGNORECASE,
)


@dataclass
class ArticleBuilder:
    article_id: str
    title: str
    section_id: str
    section_title: str
    major_id: str
    major_title: str | None
    source_revision: str
    source_file: str
    lines: list[str] = field(default_factory=list)
    source_pages: list[int] = field(default_factory=list)

    def add_line(self, line: str, page_number: int) -> None:
        if not line and (not self.lines or not self.lines[-1]):
            return
        self.lines.append(line)
        if line and (not self.source_pages or self.source_pages[-1] != page_number):
            self.source_pages.append(page_number)

    def text(self) -> str:
        lines = list(self.lines)
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines)

    def to_record(self, output_file: str) -> dict[str, Any]:
        text = self.text()
        page_start = self.source_pages[0] if self.source_pages else None
        page_end = self.source_pages[-1] if self.source_pages else None
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return {
            "id": f"d2l-article-{self.article_id}",
            "source_name": SOURCE_NAME,
            "source_url": SOURCE_URL,
            "source_file": self.source_file,
            "source_type": "pdf_article",
            "source_revision": self.source_revision,
            "title": self.title,
            "article_id": self.article_id,
            "major_id": self.major_id,
            "major_title": self.major_title,
            "section_id": self.section_id,
            "section_title": self.section_title,
            "section_path": [
                item
                for item in (
                    format_titled_id(self.major_id, self.major_title),
                    format_titled_id(self.section_id, self.section_title),
                    format_titled_id(self.article_id, self.title),
                )
                if item
            ],
            "language": "en",
            "license": LICENSE,
            "license_url": LICENSE_URL,
            "code_license_url": CODE_LICENSE_URL,
            "page_start": page_start,
            "page_end": page_end,
            "source_pages": self.source_pages,
            "text": text,
            "metadata": {
                "output_file": output_file,
                "contains_code": "```" in text,
                "contains_headings": bool(re.search(r"^#{1,6}\s+", text, re.MULTILINE)),
                "text_hash": text_hash,
                "word_count": len(re.findall(r"\S+", text)),
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split cleaned D2L page JSONL into article-level JSON files."
    )
    parser.add_argument("--pages-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--input-pdf", type=Path, default=DEFAULT_INPUT_PDF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--rebuild-pages",
        action="store_true",
        help="Rebuild the page-level JSONL before splitting articles.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing generated article JSON files.",
    )
    return parser.parse_args()


def format_titled_id(identifier: str | None, title: str | None) -> str | None:
    if not identifier:
        return None
    return f"{identifier} {title}" if title else identifier


def slugify(value: str, max_length: int = 72) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_value).strip("-").lower()
    return slug[:max_length].strip("-") or "article"


def article_filename(record: dict[str, Any]) -> str:
    return f"{record['article_id']}-{slugify(record['title'])}.json"


def read_page_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def read_toc_titles(page_records: list[dict[str, Any]]) -> dict[str, str]:
    titles: dict[str, str] = {}
    for page in page_records:
        if int(page["page_number"]) > 24:
            continue
        for line in str(page.get("text") or "").splitlines():
            match = TOC_ENTRY_RE.match(line.strip())
            if match:
                titles[match.group("id")] = match.group("title")
    return titles


def normalize_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", ascii_value).strip()


def heading_matches_toc(identifier: str, title: str, toc_titles: dict[str, str]) -> bool:
    toc_title = toc_titles.get(identifier)
    if not toc_title:
        return True

    heading = normalize_title(title)
    canonical = normalize_title(toc_title)
    return bool(
        heading == canonical
        or heading.startswith(canonical)
        or canonical.startswith(heading)
    )


def demote_heading(line: str) -> str:
    return re.sub(r"^#{1,6}\s+", "", line.strip())


def prepare_output_dir(path: Path, overwrite: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    generated_files = [
        item
        for item in path.iterdir()
        if item.is_file() and (item.suffix == ".json" or item.name == "index.jsonl")
    ]
    if generated_files and not overwrite:
        raise FileExistsError(
            f"{path} already contains generated JSON files. "
            "Pass --overwrite to replace them."
        )
    for item in generated_files:
        item.unlink()


def split_articles(page_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    builders: list[ArticleBuilder] = []
    current: ArticleBuilder | None = None
    major_id: str | None = None
    major_title: str | None = None
    section_titles: dict[str, str] = {}
    stopped = False
    toc_titles = read_toc_titles(page_records)

    def finish_current() -> None:
        nonlocal current
        if current is not None:
            builders.append(current)
            current = None

    for page in page_records:
        page_number = int(page["page_number"])
        if page_number <= 24 or stopped:
            continue

        for raw_line in str(page.get("text") or "").splitlines():
            line = raw_line.rstrip()
            stripped = line.strip()

            if STOP_HEADING_RE.match(stripped):
                finish_current()
                stopped = True
                break

            article_match = ARTICLE_HEADING_RE.match(stripped)
            if article_match:
                article_id = article_match.group("id")
                if not heading_matches_toc(
                    article_id, article_match.group("title"), toc_titles
                ):
                    if current is not None:
                        current.add_line(demote_heading(line), page_number)
                    continue

                finish_current()
                section_id = ".".join(article_id.split(".")[:2])
                title = toc_titles.get(article_id, article_match.group("title"))
                current = ArticleBuilder(
                    article_id=article_id,
                    title=title,
                    section_id=section_id,
                    section_title=section_titles.get(section_id, ""),
                    major_id=article_id.split(".")[0],
                    major_title=major_title,
                    source_revision=str(page["source_revision"]),
                    source_file=str(page["source_file"]),
                )
                continue

            section_match = SECTION_HEADING_RE.match(stripped)
            if section_match:
                section_id = section_match.group("id")
                if not heading_matches_toc(
                    section_id, section_match.group("title"), toc_titles
                ):
                    if current is not None:
                        current.add_line(demote_heading(line), page_number)
                    continue

                finish_current()
                section_title = toc_titles.get(section_id, section_match.group("title"))
                section_titles[section_id] = section_title
                major_id = section_id.split(".")[0]
                current = ArticleBuilder(
                    article_id=f"{section_id}.0",
                    title=section_title,
                    section_id=section_id,
                    section_title=section_title,
                    major_id=major_id,
                    major_title=major_title,
                    source_revision=str(page["source_revision"]),
                    source_file=str(page["source_file"]),
                )
                continue

            major_match = MAJOR_HEADING_RE.match(stripped)
            if major_match:
                major_candidate = major_match.group("id")
                if major_candidate.isalpha() and major_candidate not in toc_titles:
                    if current is not None:
                        current.add_line(demote_heading(line), page_number)
                    continue
                if not heading_matches_toc(
                    major_candidate, major_match.group("title"), toc_titles
                ):
                    if current is not None:
                        current.add_line(demote_heading(line), page_number)
                    continue

                finish_current()
                major_id = major_candidate
                major_title = toc_titles.get(major_id, major_match.group("title"))
                continue

            if current is not None:
                current.add_line(line, page_number)

    finish_current()

    records: list[dict[str, Any]] = []
    for builder in builders:
        record = builder.to_record(output_file="")
        filename = article_filename(record)
        record["metadata"]["output_file"] = filename
        records.append(record)
    return records


def write_articles(records: list[dict[str, Any]], output_dir: Path) -> None:
    manifest_articles: list[dict[str, Any]] = []
    for record in records:
        filename = record["metadata"]["output_file"]
        with (output_dir / filename).open("w", encoding="utf-8") as output:
            json.dump(record, output, ensure_ascii=False, indent=2)
            output.write("\n")
        manifest_articles.append(
            {
                "article_id": record["article_id"],
                "title": record["title"],
                "file": filename,
                "page_start": record["page_start"],
                "page_end": record["page_end"],
                "word_count": record["metadata"]["word_count"],
            }
        )

    manifest = {
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "article_count": len(records),
        "articles": manifest_articles,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main() -> int:
    args = parse_args()
    if args.rebuild_pages or not args.pages_jsonl.exists():
        convert_pdf(args.input_pdf, args.pages_jsonl, max_pages=None)
    if not args.pages_jsonl.exists():
        print(f"Missing page JSONL: {args.pages_jsonl}", file=sys.stderr)
        return 1

    page_records = read_page_records(args.pages_jsonl)
    article_records = split_articles(page_records)
    prepare_output_dir(args.output_dir, overwrite=args.overwrite)
    write_articles(article_records, args.output_dir)
    print(f"Wrote {len(article_records)} articles to {args.output_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
