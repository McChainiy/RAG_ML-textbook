from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.graph import DEFAULT_NO_ANSWER, KnowledgeGraph
from rag_bot.llm import GroundedAnswer
from rag_bot.retrieval import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.questions: list[str] = []

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        self.questions.append(question)
        return self.chunks


class FakeLLMClient:
    def __init__(self, answer: GroundedAnswer) -> None:
        self.answer_value = answer
        self.calls = 0

    def answer(
        self,
        *,
        question: str,
        context: list[RetrievedChunk],
    ) -> GroundedAnswer:
        self.calls += 1
        return self.answer_value


class KnowledgeGraphTests(unittest.TestCase):
    def test_returns_no_answer_when_retrieval_is_empty(self) -> None:
        llm = FakeLLMClient(GroundedAnswer("unused", True, ["chunk-1"]))
        graph = KnowledgeGraph(retriever=FakeRetriever([]), llm_client=llm)

        result = graph.run("What is dropout?")

        self.assertFalse(result.has_answer)
        self.assertEqual(result.answer, DEFAULT_NO_ANSWER)
        self.assertEqual(result.citations, [])
        self.assertEqual(llm.calls, 0)

    def test_returns_llm_answer_when_context_is_available(self) -> None:
        chunk = RetrievedChunk(
            chunk_id="d2l-chunk-5.6.0-0001",
            text="Dropout randomly disables hidden units during training.",
        )
        llm = FakeLLMClient(
            GroundedAnswer(
                answer="Dropout randomly disables hidden units during training.",
                has_answer=True,
                citations=[chunk.chunk_id],
            )
        )
        graph = KnowledgeGraph(retriever=FakeRetriever([chunk]), llm_client=llm)

        result = graph.run("What is dropout?")

        self.assertTrue(result.has_answer)
        self.assertEqual(result.citations, [chunk.chunk_id])
        self.assertIn("Dropout randomly disables", result.answer)
        self.assertEqual(llm.calls, 1)

    def test_returns_no_answer_when_llm_rejects_context(self) -> None:
        chunk = RetrievedChunk(chunk_id="d2l-chunk-1", text="Unrelated context.")
        llm = FakeLLMClient(GroundedAnswer("", False, []))
        graph = KnowledgeGraph(retriever=FakeRetriever([chunk]), llm_client=llm)

        result = graph.run("What is dropout?")

        self.assertFalse(result.has_answer)
        self.assertEqual(result.answer, DEFAULT_NO_ANSWER)


if __name__ == "__main__":
    unittest.main()
