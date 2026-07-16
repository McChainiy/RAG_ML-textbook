"""Shared data objects for the RAG flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """One retrieved knowledge-base chunk."""

    id: str
    text: str
    title: str
    article_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    source_url: str | None = None
    score: float | None = None

    @classmethod
    def from_qdrant(cls, point: Any) -> "Chunk | None":
        payload = dict(getattr(point, "payload", None) or {})
        text = str(payload.get("text") or "").strip()
        chunk_id = str(payload.get("chunk_id") or getattr(point, "id", "")).strip()
        if not text or not chunk_id:
            return None

        return cls(
            id=chunk_id,
            text=text,
            title=str(payload.get("title") or "Untitled"),
            article_id=optional_str(payload.get("article_id")),
            page_start=optional_int(payload.get("page_start")),
            page_end=optional_int(payload.get("page_end")),
            source_url=optional_str(payload.get("source_url")),
            score=optional_float(getattr(point, "score", None)),
        )

    def source_line(self) -> str:
        article = f"article {self.article_id}: " if self.article_id else ""
        pages = ""
        if self.page_start and self.page_end:
            value = (
                str(self.page_start)
                if self.page_start == self.page_end
                else f"{self.page_start}-{self.page_end}"
            )
            pages = f", pages {value}"
        score = f", score={self.score:.3f}" if self.score is not None else ""
        url = f" ({self.source_url})" if self.source_url else ""
        return f"{article}{self.title}{pages}, chunk {self.id}{score}{url}"


@dataclass(frozen=True)
class LlmAnswer:
    """Raw LLM decision before graph fallback handling."""

    text: str
    has_answer: bool
    citations: list[str]


@dataclass(frozen=True)
class RagAnswer:
    """Final answer returned by the graph."""

    text: str
    has_answer: bool
    chunks: list[Chunk]


def optional_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def optional_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
