"""Extract cleaned, page-level Markdown-like text from the D2L PDF."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable

try:
    import pdfplumber
except ImportError:  # pragma: no cover - depends on the local runtime.
    print(
        "Missing dependency: pdfplumber. Run this script with the bundled Codex "
        "Python runtime or install pdfplumber explicitly.",
        file=sys.stderr,
    )
    raise


DEFAULT_INPUT_PDF = Path("data/raw/ml-textbook/d2l-en-mxnet.pdf")
DEFAULT_OUTPUT_JSONL = Path("data/processed/ml-textbook/documents/d2l-pdf-pages.jsonl")

SOURCE_NAME = "Dive into Deep Learning"
SOURCE_URL = "https://github.com/d2l-ai/d2l-en"
LICENSE = "CC BY-SA 4.0"
LICENSE_URL = "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE"
CODE_LICENSE_URL = "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE-SAMPLECODE"

HEADER_BOTTOM = 58.0
FOOTER_TOP_OFFSET = 42.0
LEFT_MARGIN_MAX_X = 122.0
SMALL_MARK_SIZE = 7.5
LINE_Y_TOLERANCE = 3.2
CONTENTS_FIRST_PAGE = 3
CONTENTS_LAST_PAGE = 24

SECTION_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)+|[A-Z]\.\d+(?:\.\d+)*)\s+[A-Z0-9]"
)
CHAPTER_HEADING_RE = re.compile(r"^(?:\d+|[A-Z])\s+[A-Z][A-Za-z0-9]")
TOC_ENTRY_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*|[A-Z]\.\d+(?:\.\d+)*)?\s*.+\s+"
    r"(?:page\s+)?(?:[ivxlcdm]+|\d+)$",
    re.IGNORECASE,
)
CONTINUED_RE = re.compile(r"^\(?continued from previous page\)?$", re.IGNORECASE)
CONTINUED_PHRASE_RE = re.compile(
    r"\s+(?:[-\u2013]\s+)?continued from previous page",
    re.IGNORECASE,
)
ARTIFACT_RE = re.compile(r"^[!*.+=\-_/\\|()[\]{}<>:;, •·]{1,6}$")
TERMINAL_PUNCTUATION = tuple(".?!:")
KEEP_HYPHEN_STEMS = {
    "cross",
    "data",
    "domain",
    "end",
    "feature",
    "fine",
    "hand",
    "hands",
    "high",
    "large",
    "least",
    "long",
    "low",
    "model",
    "multi",
    "non",
    "object",
    "one",
    "problem",
    "query",
    "real",
    "self",
    "sequence",
    "short",
    "state",
    "task",
    "time",
    "two",
    "user",
    "well",
}


@dataclass(frozen=True)
class Word:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    fontname: str

    @property
    def is_bold(self) -> bool:
        return "Bold" in self.fontname or "SFBX" in self.fontname

    @property
    def is_mono(self) -> bool:
        return (
            "Inconsolata" in self.fontname
            or "Mono" in self.fontname
            or "CMTT" in self.fontname
        )


@dataclass(frozen=True)
class Line:
    text: str
    words: tuple[Word, ...]
    x0: float
    x1: float
    top: float
    bottom: float
    avg_size: float
    max_size: float
    bold_ratio: float
    mono_ratio: float

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def is_code(self) -> bool:
        if self.word_count == 0:
            return False
        if self.mono_ratio >= 0.58:
            return True
        return self.mono_ratio >= 0.40 and looks_like_code(self.text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert the D2L PDF into cleaned page-level JSONL records."
    )
    parser.add_argument("--input-pdf", type=Path, default=DEFAULT_INPUT_PDF)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional limit for quick local checks.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def should_skip_word(raw_word: dict[str, Any], page_height: float) -> bool:
    text = str(raw_word.get("text", "")).strip()
    if not text:
        return True
    if text in {"!", "•", "·"}:
        return True

    top = float(raw_word["top"])
    bottom = float(raw_word.get("bottom", top))
    x1 = float(raw_word["x1"])
    size = float(raw_word.get("size") or 0.0)

    if top < HEADER_BOTTOM:
        return True
    if bottom > page_height - FOOTER_TOP_OFFSET:
        return True
    if x1 < LEFT_MARGIN_MAX_X and size <= 9.5:
        return True
    if size <= SMALL_MARK_SIZE and text.isdigit():
        return True
    return False


def to_word(raw_word: dict[str, Any]) -> Word:
    top = float(raw_word["top"])
    return Word(
        text=str(raw_word["text"]).strip(),
        x0=float(raw_word["x0"]),
        x1=float(raw_word["x1"]),
        top=top,
        bottom=float(raw_word.get("bottom", top)),
        size=float(raw_word.get("size") or 0.0),
        fontname=str(raw_word.get("fontname") or ""),
    )


def group_lines(words: Iterable[Word]) -> list[Line]:
    sorted_words = sorted(words, key=lambda word: (word.top, word.x0))
    grouped: list[list[Word]] = []

    for word in sorted_words:
        if not grouped:
            grouped.append([word])
            continue

        current = grouped[-1]
        current_top = median(item.top for item in current)
        if abs(word.top - current_top) <= LINE_Y_TOLERANCE:
            current.append(word)
        else:
            grouped.append([word])

    lines: list[Line] = []
    for line_words in grouped:
        line_words.sort(key=lambda word: word.x0)
        text = normalize_inline_spacing(" ".join(word.text for word in line_words))
        if not text or is_noise_line(text):
            continue

        char_count = sum(len(word.text) for word in line_words) or 1
        bold_chars = sum(len(word.text) for word in line_words if word.is_bold)
        mono_chars = sum(len(word.text) for word in line_words if word.is_mono)
        sizes = [word.size for word in line_words]
        lines.append(
            Line(
                text=text,
                words=tuple(line_words),
                x0=min(word.x0 for word in line_words),
                x1=max(word.x1 for word in line_words),
                top=min(word.top for word in line_words),
                bottom=max(word.bottom for word in line_words),
                avg_size=sum(sizes) / len(sizes),
                max_size=max(sizes),
                bold_ratio=bold_chars / char_count,
                mono_ratio=mono_chars / char_count,
            )
        )
    return lines


def normalize_inline_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = CONTINUED_PHRASE_RE.sub("", text)
    text = re.sub(r"\s+([,.;:?!%)}\]])", r"\1", text)
    text = re.sub(r"([({\[])\s+", r"\1", text)
    text = re.sub(r"\s+([’'])", r"\1", text)
    text = re.sub(r"([“])\s+", r"\1", text)
    text = re.sub(r"\s+([”])", r"\1", text)
    return text


def is_noise_line(text: str) -> bool:
    if CONTINUED_RE.match(text):
        return True
    if ARTIFACT_RE.match(text) and not any(char.isalnum() for char in text):
        return True
    return False


def looks_like_code(text: str) -> bool:
    stripped = text.strip()
    return bool(
        re.match(
            r"^(?:>>>|\.\.\.|@|def |class |from |import |return |raise |for |if |"
            r"elif |else:|with |while |try:|except |[A-Za-z_][\w.]*\s*=)",
            stripped,
        )
        or stripped.endswith(":")
        or "self." in stripped
    )


def looks_like_toc_entry(text: str, page_number: int) -> bool:
    return is_contents_page(page_number) and bool(TOC_ENTRY_RE.match(text))


def is_contents_page(page_number: int) -> bool:
    return CONTENTS_FIRST_PAGE <= page_number <= CONTENTS_LAST_PAGE


def heading_level(line: Line, page_number: int) -> int:
    text = line.text
    if is_contents_page(page_number):
        return 1 if text == "Contents" else 0
    if line.is_code or looks_like_toc_entry(text, page_number):
        return 0
    if text == "Contents":
        return 1
    if len(text) > 110 or text.endswith(TERMINAL_PUNCTUATION):
        return 0
    if line.avg_size >= 15.0:
        return 1
    if line.avg_size >= 12.0:
        return 2
    if CHAPTER_HEADING_RE.match(text) and not SECTION_HEADING_RE.match(text):
        return 1
    if SECTION_HEADING_RE.match(text):
        section_id = text.split(maxsplit=1)[0]
        return 2 if section_id.count(".") == 1 else 3
    if line.bold_ratio >= 0.60 and line.word_count <= 12:
        return 3
    return 0


def should_break_paragraph(previous: Line | None, current: Line) -> bool:
    if previous is None:
        return False
    vertical_gap = current.top - previous.bottom
    if vertical_gap >= 10.0:
        return True
    if previous.text.endswith(TERMINAL_PUNCTUATION) and current.x0 - previous.x0 >= 18.0:
        return True
    return False


def join_paragraph(lines: list[str]) -> str:
    if not lines:
        return ""

    paragraph = lines[0]
    for line in lines[1:]:
        if should_remove_linebreak_hyphen(paragraph, line):
            paragraph = paragraph[:-1] + line
        elif paragraph.endswith("-") and line and line[0].islower():
            paragraph = paragraph + line
        else:
            paragraph = f"{paragraph} {line}"
    return normalize_inline_spacing(paragraph)


def should_remove_linebreak_hyphen(paragraph: str, next_line: str) -> bool:
    if not paragraph.endswith("-") or not next_line or not next_line[0].islower():
        return False

    previous_match = re.search(r"([A-Za-z]+)-$", paragraph)
    next_match = re.match(r"([a-z]+)", next_line)
    if not previous_match or not next_match:
        return False

    previous_stem = previous_match.group(1).lower()
    next_stem = next_match.group(1).lower()
    if previous_stem in KEEP_HYPHEN_STEMS or len(next_stem) <= 2:
        return False
    return True


def code_block(lines: list[Line]) -> str:
    if not lines:
        return ""
    base_x = min(line.x0 for line in lines)
    rendered: list[str] = []
    for line in lines:
        indent = max(0, round((line.x0 - base_x) / 4.5))
        rendered.append(f"{' ' * indent}{line.text}")
    return "```python\n" + "\n".join(rendered).rstrip() + "\n```"


def format_page(lines: list[Line], page_number: int) -> tuple[str, list[dict[str, Any]]]:
    if is_contents_page(page_number):
        blocks = []
        headings = []
        for line in lines:
            if line.text == "Contents":
                blocks.append("# Contents")
                headings.append({"level": 1, "text": line.text, "y": round(line.top, 2)})
            else:
                blocks.append(line.text)
        return "\n".join(blocks).strip(), headings

    blocks: list[str] = []
    headings: list[dict[str, Any]] = []
    paragraph_lines: list[str] = []
    code_lines: list[Line] = []
    previous_text_line: Line | None = None

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        paragraph = join_paragraph(paragraph_lines)
        if paragraph:
            blocks.append(paragraph)
        paragraph_lines = []

    def flush_code() -> None:
        nonlocal code_lines
        block = code_block(code_lines)
        if block:
            blocks.append(block)
        code_lines = []

    for line in lines:
        if line.is_code:
            flush_paragraph()
            code_lines.append(line)
            previous_text_line = line
            continue

        flush_code()
        level = heading_level(line, page_number)
        if level:
            flush_paragraph()
            blocks.append(f"{'#' * level} {line.text}")
            headings.append(
                {
                    "level": level,
                    "text": line.text,
                    "y": round(line.top, 2),
                }
            )
            previous_text_line = line
            continue

        if should_break_paragraph(previous_text_line, line):
            flush_paragraph()
        paragraph_lines.append(line.text)
        previous_text_line = line

    flush_paragraph()
    flush_code()
    text = "\n\n".join(block for block in blocks if block).strip()
    return text, headings


def extract_page(page: Any, page_number: int) -> tuple[str, list[dict[str, Any]]]:
    raw_words = page.extract_words(
        x_tolerance=1,
        y_tolerance=3,
        keep_blank_chars=False,
        use_text_flow=False,
        extra_attrs=["size", "fontname"],
    )
    words = [
        to_word(word)
        for word in raw_words
        if not should_skip_word(word, float(page.height))
    ]
    lines = group_lines(words)
    return format_page(lines, page_number)


def make_record(
    *,
    page_number: int,
    total_pages: int,
    input_pdf: Path,
    pdf_checksum: str,
    text: str,
    headings: list[dict[str, Any]],
) -> dict[str, Any]:
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "id": f"d2l-pdf-page-{page_number:04d}",
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "source_file": input_pdf.as_posix(),
        "source_type": "pdf_page",
        "source_revision": f"pdf_sha256:{pdf_checksum}",
        "title": headings[0]["text"] if headings else None,
        "section_path": [heading["text"] for heading in headings],
        "language": "en",
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "code_license_url": CODE_LICENSE_URL,
        "page_number": page_number,
        "total_pages": total_pages,
        "text": text,
        "metadata": {
            "headings": headings,
            "contains_code": "```" in text,
            "contains_headings": bool(headings),
            "text_hash": text_hash,
            "word_count": len(re.findall(r"\S+", text)),
            "source_checksum_sha256": pdf_checksum,
        },
    }


def convert_pdf(input_pdf: Path, output_jsonl: Path, max_pages: int | None) -> int:
    if not input_pdf.exists():
        raise FileNotFoundError(f"Input PDF does not exist: {input_pdf}")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    pdf_checksum = file_sha256(input_pdf)

    written = 0
    non_empty = 0
    with pdfplumber.open(input_pdf) as pdf, output_jsonl.open(
        "w", encoding="utf-8"
    ) as output:
        total_pages = len(pdf.pages)
        page_limit = total_pages if max_pages is None else min(max_pages, total_pages)
        for page_number, page in enumerate(pdf.pages[:page_limit], start=1):
            text, headings = extract_page(page, page_number)
            if text:
                non_empty += 1
            record = make_record(
                page_number=page_number,
                total_pages=total_pages,
                input_pdf=input_pdf,
                pdf_checksum=pdf_checksum,
                text=text,
                headings=headings,
            )
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(
        f"Wrote {written} page records ({non_empty} non-empty) to {output_jsonl}",
        file=sys.stderr,
    )
    return written


def main() -> int:
    args = parse_args()
    convert_pdf(args.input_pdf, args.output_jsonl, args.max_pages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
