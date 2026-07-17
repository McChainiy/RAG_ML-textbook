#!/usr/bin/env python3
"""Select balanced dev/test subsets from the synthetic question pool."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


INPUT = Path("eval/questions/questions_synthetic.jsonl")
DEV_OUTPUT = Path("eval/questions/questions_dev.jsonl")
TEST_OUTPUT = Path("eval/questions/questions_test.jsonl")
DEV_PER_TYPE = 16
TEST_PER_TYPE = 8


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.input)
    dev, test = select_splits(
        rows,
        dev_per_type=args.dev_per_type,
        test_per_type=args.test_per_type,
    )

    write_jsonl(args.dev_output, dev)
    write_jsonl(args.test_output, test)
    print_summary("dev", dev, args.dev_output)
    print_summary("test", test, args.test_output)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create balanced dev/test files from synthetic questions."
    )
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--dev-output", type=Path, default=DEV_OUTPUT)
    parser.add_argument("--test-output", type=Path, default=TEST_OUTPUT)
    parser.add_argument("--dev-per-type", type=int, default=DEV_PER_TYPE)
    parser.add_argument("--test-per-type", type=int, default=TEST_PER_TYPE)
    return parser.parse_args()


def select_splits(
    rows: list[dict],
    *,
    dev_per_type: int,
    test_per_type: int,
) -> tuple[list[dict], list[dict]]:
    grouped = group_by_type(rows)
    dev: list[dict] = []
    test: list[dict] = []

    for question_type in sorted(grouped):
        group = grouped[question_type]
        needed = dev_per_type + test_per_type
        if len(group) < needed:
            raise ValueError(
                f"Need {needed} rows for {question_type}, found {len(group)}"
            )

        selected = [group[index] for index in spaced_indices(len(group), needed)]
        dev.extend(mark_split(selected[:dev_per_type], "dev"))
        test.extend(mark_split(selected[dev_per_type:], "test"))

    return sort_selected(dev), sort_selected(test)


def group_by_type(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["question_type"])].append(row)
    return dict(grouped)


def spaced_indices(total: int, count: int) -> list[int]:
    if count > total:
        raise ValueError("count must not exceed total")
    if count == 1:
        return [total // 2]
    return sorted({round(index * (total - 1) / (count - 1)) for index in range(count)})


def mark_split(rows: Iterable[dict], split: str) -> list[dict]:
    return [
        {
            **row,
            "split": split,
            "review_status": "synthetic_selected",
        }
        for row in rows
    ]


def sort_selected(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: (str(row["question_type"]), str(row["id"])))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_summary(name: str, rows: list[dict], path: Path) -> None:
    print(f"Wrote {len(rows)} {name} rows to {path}")
    for field in ["question_type", "difficulty", "scope", "answerable"]:
        counts = Counter(row[field] for row in rows)
        formatted = ", ".join(f"{key}={counts[key]}" for key in sorted(counts))
        print(f"  {field}: {formatted}")


if __name__ == "__main__":
    raise SystemExit(main())
