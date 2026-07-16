"""Small retrieval contracts shared by the answer graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class RetrievedChunk:
    """One text chunk returned by vector retrieval."""

    chunk_id: str
    text: str
    score: float | None = None
    payload: dict[str, Any] = field(default_factory=dict)


class Retriever(Protocol):
    """Anything that can retrieve knowledge-base chunks for a question."""

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Return chunks ordered from most relevant to least relevant."""
