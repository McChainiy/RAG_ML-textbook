"""Small RAG graph: retrieve context, then answer from it."""

from __future__ import annotations

from rag_bot.models import Chunk, LlmAnswer, RagAnswer


NO_ANSWER = "The knowledge base does not contain an answer to this question."


class RagGraph:
    """The whole runtime flow for one user question."""

    def __init__(self, retriever, llm) -> None:
        self.retriever = retriever
        self.llm = llm

    def ask(self, question: str) -> RagAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")

        chunks = self.retriever.search(question)
        if not chunks:
            return RagAnswer(text=NO_ANSWER, has_answer=False, chunks=[])

        answer = self.llm.answer(question, chunks)
        if not answer.has_answer or not answer.text:
            return RagAnswer(text=NO_ANSWER, has_answer=False, chunks=[])

        return RagAnswer(
            text=answer.text,
            has_answer=True,
            chunks=cited_chunks(answer, chunks),
        )


def cited_chunks(answer: LlmAnswer, chunks: list[Chunk]) -> list[Chunk]:
    cited = {chunk_id for chunk_id in answer.citations}
    return [chunk for chunk in chunks if not cited or chunk.id in cited]
