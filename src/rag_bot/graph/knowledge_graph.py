"""Minimal RAG answer graph."""

from __future__ import annotations

from dataclasses import dataclass, replace

from rag_bot.llm.contracts import GroundedAnswer, GroundedLLMClient
from rag_bot.retrieval.contracts import RetrievedChunk, Retriever


DEFAULT_NO_ANSWER = "The knowledge base does not contain an answer to this question."


@dataclass(frozen=True)
class GraphState:
    """State passed between graph nodes."""

    question: str
    context: list[RetrievedChunk]
    answer: str | None = None
    has_answer: bool = False
    citations: list[str] | None = None


@dataclass(frozen=True)
class GraphResult:
    """User-facing graph result."""

    question: str
    answer: str
    has_answer: bool
    citations: list[str]
    context: list[RetrievedChunk]


class KnowledgeGraph:
    """Two-node RAG flow: retrieve context, then answer from that context."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        llm_client: GroundedLLMClient,
        no_answer_message: str = DEFAULT_NO_ANSWER,
    ) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        self._no_answer_message = no_answer_message

    def run(self, question: str) -> GraphResult:
        """Run the graph for one user question."""

        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question must not be empty")

        state = GraphState(
            question=normalized_question,
            context=[],
            citations=[],
        )
        state = self._retrieve_node(state)
        state = self._answer_node(state)
        return GraphResult(
            question=state.question,
            answer=state.answer or self._no_answer_message,
            has_answer=state.has_answer,
            citations=state.citations or [],
            context=state.context,
        )

    def _retrieve_node(self, state: GraphState) -> GraphState:
        context = self._retriever.retrieve(state.question)
        return replace(state, context=context)

    def _answer_node(self, state: GraphState) -> GraphState:
        if not state.context:
            return replace(
                state,
                answer=self._no_answer_message,
                has_answer=False,
                citations=[],
            )

        grounded_answer = self._llm_client.answer(
            question=state.question,
            context=state.context,
        )
        if not is_usable_answer(grounded_answer):
            return replace(
                state,
                answer=self._no_answer_message,
                has_answer=False,
                citations=[],
            )

        return replace(
            state,
            answer=grounded_answer.answer.strip(),
            has_answer=True,
            citations=grounded_answer.citations,
        )


def is_usable_answer(answer: GroundedAnswer) -> bool:
    return answer.has_answer and bool(answer.answer.strip())
