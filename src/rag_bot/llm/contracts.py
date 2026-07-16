"""LLM contracts for grounded answer generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from rag_bot.retrieval.contracts import RetrievedChunk


@dataclass(frozen=True)
class GroundedAnswer:
    """Answer produced from retrieved context."""

    answer: str
    has_answer: bool
    citations: list[str]


class GroundedLLMClient(Protocol):
    """LLM adapter that answers only from retrieved chunks."""

    def answer(
        self,
        *,
        question: str,
        context: list[RetrievedChunk],
    ) -> GroundedAnswer:
        """Return a grounded answer or say that context is insufficient."""
