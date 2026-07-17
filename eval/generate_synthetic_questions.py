#!/usr/bin/env python3
"""Generate a synthetic retrieval dataset from the D2L PDF table of contents."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


PDF = Path("data/raw/ml-textbook/d2l-en-mxnet.pdf")
OUTPUT = Path("eval/questions_synthetic.jsonl")
QUESTION_COUNT = 480
SOURCE_NAME = "Dive into Deep Learning"

TOC_RE = re.compile(
    r"^(?P<id>(?:\d+|[A-Z])(?:\.\d+){0,2})\s+(?P<title>.+?)\s+"
    r"(?:[ivxlcdm]+|\d+)$",
    re.IGNORECASE,
)
SKIP_TITLE_RE = re.compile(r"^(summary|exercises?)$", re.IGNORECASE)
GENERIC_TITLES = {
    "basics",
    "classification",
    "concise implementation",
    "data",
    "implementation",
    "implementation from scratch",
    "method",
    "model",
    "operations",
    "prediction",
    "the algorithm",
    "the dataset",
    "the model",
    "training",
}


@dataclass(frozen=True)
class TocItem:
    raw_id: str
    article_id: str
    title: str
    chapter_id: str
    chapter_title: str
    section_id: str | None
    section_title: str | None


@dataclass(frozen=True)
class QuestionSpec:
    question_type: str
    difficulty: str
    scope: str
    build: Callable[[TocItem, list[TocItem]], dict | None]


def main() -> int:
    args = parse_args()
    toc = read_toc(args.pdf)
    items = article_items(toc)
    questions = generate_questions(items, args.count)
    write_jsonl(args.output, questions)

    print(f"Read {len(toc)} TOC entries from {args.pdf}")
    print(f"Wrote {len(questions)} synthetic questions to {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic retrieval questions from the D2L PDF."
    )
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--count", type=int, default=QUESTION_COUNT)
    return parser.parse_args()


def read_toc(pdf: Path) -> dict[str, str]:
    import pdfplumber

    toc: dict[str, str] = {}
    with pdfplumber.open(pdf) as book:
        for page in book.pages[:30]:
            text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
            for line in text.splitlines():
                match = TOC_RE.match(clean_line(line))
                if match:
                    toc[match.group("id")] = clean_title(match.group("title"))
    return toc


def article_items(toc: dict[str, str]) -> list[TocItem]:
    items: list[TocItem] = []
    for raw_id, title in toc.items():
        parts = raw_id.split(".")
        if len(parts) < 2 or SKIP_TITLE_RE.match(title):
            continue

        chapter_id = parts[0]
        section_id = ".".join(parts[:2])
        article_id = raw_id if len(parts) == 3 else f"{raw_id}.0"
        item = TocItem(
            raw_id=raw_id,
            article_id=article_id,
            title=title,
            chapter_id=chapter_id,
            chapter_title=toc.get(chapter_id, f"Chapter {chapter_id}"),
            section_id=section_id,
            section_title=toc.get(section_id),
        )
        if useful_title(item):
            items.append(item)
    return sorted(items, key=lambda item: id_key(item.article_id))


def generate_questions(items: list[TocItem], target_count: int) -> list[dict]:
    by_chapter = group_by(items, lambda item: item.chapter_id)
    specs = specs_for_dataset()
    chapters = chapter_ids(by_chapter)
    quotas = question_quotas(target_count, len(specs))
    questions = []
    seen_questions: set[str] = set()

    for spec, quota in zip(specs, quotas, strict=True):
        positions = {chapter: 0 for chapter in chapters}
        attempts = 0
        written_for_spec = 0
        while written_for_spec < quota and attempts < len(items) * 4:
            chapter = chapters[attempts % len(chapters)]
            pool = by_chapter[chapter]
            item = pool[positions[chapter] % len(pool)]
            positions[chapter] += 1
            attempts += 1

            record = spec.build(item, pool)
            if not record or record["question"] in seen_questions:
                continue

            seen_questions.add(record["question"])
            questions.append(make_question(len(questions) + 1, spec, item, record))
            written_for_spec += 1

        if written_for_spec < quota:
            raise RuntimeError(
                f"Generated only {written_for_spec}/{quota} questions "
                f"for type {spec.question_type}"
            )

    return questions


def question_quotas(total: int, buckets: int) -> list[int]:
    base = total // buckets
    remainder = total % buckets
    return [base + (1 if index < remainder else 0) for index in range(buckets)]


def make_question(
    number: int,
    spec: QuestionSpec,
    item: TocItem,
    record: dict,
) -> dict:
    return {
        "id": f"synthetic_{number:04d}",
        "question": record["question"],
        "relevant_article_ids": record["relevant_article_ids"],
        "primary_article_id": record.get("primary_article_id"),
        "answerable": bool(record["relevant_article_ids"]),
        "question_type": spec.question_type,
        "difficulty": spec.difficulty,
        "scope": spec.scope,
        "topic": item.chapter_title,
        "chapter_id": item.chapter_id,
        "chapter_title": item.chapter_title,
        "section_id": item.section_id,
        "section_title": item.section_title,
        "source_pdf": "data/raw/ml-textbook/d2l-en-mxnet.pdf",
        "source_name": SOURCE_NAME,
        "synthetic": True,
    }


def specs_for_dataset() -> list[QuestionSpec]:
    return [
        QuestionSpec("definition", "easy", "single_article", definition_question),
        QuestionSpec("explanation", "medium", "single_article", explanation_question),
        QuestionSpec("procedure", "medium", "single_article", procedure_question),
        QuestionSpec("application", "medium", "single_article", application_question),
        QuestionSpec("formula_concept", "hard", "single_article", formula_question),
        QuestionSpec("comparison", "hard", "neighboring_articles", comparison_question),
        QuestionSpec("multi_hop", "hard", "section", multi_hop_question),
        QuestionSpec("negative", "medium", "out_of_scope", negative_question),
    ]


def definition_question(item: TocItem, _: list[TocItem]) -> dict:
    return one_article(item, f"What does the book explain about {term(item)}?")


def explanation_question(item: TocItem, _: list[TocItem]) -> dict:
    return one_article(
        item,
        f"Why does {term(item)} matter in {topic_phrase(item)}?",
    )


def procedure_question(item: TocItem, _: list[TocItem]) -> dict:
    return one_article(
        item,
        f"How does the book approach {term(item)}?",
    )


def application_question(item: TocItem, _: list[TocItem]) -> dict:
    return one_article(
        item,
        f"When is {term(item)} useful in a machine learning workflow?",
    )


def formula_question(item: TocItem, _: list[TocItem]) -> dict:
    return one_article(
        item,
        f"What key mathematical or modeling idea does {term(item)} introduce?",
    )


def comparison_question(item: TocItem, pool: list[TocItem]) -> dict | None:
    other = neighbor(item, pool)
    if not other:
        return None
    return {
        "question": f"How does {term(item)} differ from {term(other)}?",
        "relevant_article_ids": [item.article_id, other.article_id],
        "primary_article_id": item.article_id,
    }


def multi_hop_question(item: TocItem, pool: list[TocItem]) -> dict | None:
    related = same_section(item, pool)
    if len(related) < 2:
        return None
    selected = related[:3]
    names = ", ".join(term(entry) for entry in selected[:-1])
    question = (
        f"How do {names}, and {term(selected[-1])} fit together in "
        f"{item.section_title or item.chapter_title}?"
    )
    return {
        "question": question,
        "relevant_article_ids": [entry.article_id for entry in selected],
        "primary_article_id": item.article_id,
    }


def negative_question(item: TocItem, _: list[TocItem]) -> dict:
    distractor = negative_topics()[int_id(item.article_id) % len(negative_topics())]
    return {
        "question": (
            f"What does the book say about {distractor} when discussing {term(item)}?"
        ),
        "relevant_article_ids": [],
        "primary_article_id": None,
    }


def one_article(item: TocItem, question: str) -> dict:
    return {
        "question": question,
        "relevant_article_ids": [item.article_id],
        "primary_article_id": item.article_id,
    }


def neighbor(item: TocItem, pool: list[TocItem]) -> TocItem | None:
    section_items = [entry for entry in pool if entry.section_id == item.section_id]
    candidates = section_items if len(section_items) > 1 else pool
    for entry in candidates:
        if entry.article_id != item.article_id and useful_title(entry):
            return entry
    return None


def same_section(item: TocItem, pool: list[TocItem]) -> list[TocItem]:
    section_items = [
        entry
        for entry in pool
        if entry.section_id == item.section_id and useful_title(entry)
    ]
    return section_items[:3] if len(section_items) >= 2 else []


def term(item: TocItem) -> str:
    title = item.title
    normalized = title.lower()
    if normalized in GENERIC_TITLES:
        return f"{normalized} in {item.section_title or item.chapter_title}"
    if normalized == "reading the dataset":
        return f"reading the dataset for {item.section_title or item.chapter_title}"
    return title


def topic_phrase(item: TocItem) -> str:
    if item.section_title and item.section_title != item.title:
        return item.section_title
    return item.chapter_title


def useful_title(item: TocItem) -> bool:
    title = item.title.strip()
    if len(title) < 3 or SKIP_TITLE_RE.match(title):
        return False
    if re.fullmatch(r"[\d\s.,:;()=+-]+", title):
        return False
    return True


def group_by(items: list[TocItem], key: Callable[[TocItem], str]) -> dict[str, list[TocItem]]:
    grouped: dict[str, list[TocItem]] = defaultdict(list)
    for item in items:
        grouped[key(item)].append(item)
    return dict(grouped)


def chapter_ids(by_chapter: dict[str, list[TocItem]]) -> list[str]:
    return sorted(by_chapter, key=id_key)


def id_key(identifier: str) -> tuple:
    parts = identifier.split(".")
    key = []
    for part in parts:
        key.append((0, int(part)) if part.isdigit() else (1, part))
    return tuple(key)


def int_id(identifier: str) -> int:
    value = 0
    for char in identifier:
        value = value * 31 + ord(char)
    return value


def clean_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def clean_title(title: str) -> str:
    title = re.sub(r"\.{2,}", " ", title)
    return clean_line(title)


def negative_topics() -> list[str]:
    return [
        "Kubernetes cluster autoscaling",
        "SQL database indexing strategies",
        "mobile app store review rules",
        "blockchain consensus protocols",
        "browser cookie policy configuration",
        "Terraform state management",
        "OAuth consent screen setup",
        "Linux kernel driver signing",
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
