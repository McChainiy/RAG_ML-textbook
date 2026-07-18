from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.graph import NO_ANSWER, RagGraph
from rag_bot.graph.rag_graph import (
    FINALIZE_ANSWER_NODE,
    GENERATE_ANSWER_NODE,
    NO_ANSWER_NODE,
    RETRIEVE_NODE,
)
from rag_bot.models import Chunk, LlmAnswer


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, question: str) -> list[Chunk]:
        return self.chunks


class FakeLlm:
    def __init__(self, answer: LlmAnswer) -> None:
        self.answer_value = answer
        self.calls = 0

    def answer(self, question: str, chunks: list[Chunk]) -> LlmAnswer:
        self.calls += 1
        return self.answer_value


class RagGraphTests(unittest.TestCase):
    def test_graph_has_explicit_nodes(self) -> None:
        graph = RagGraph(
            retriever=FakeRetriever([]),
            llm=FakeLlm(LlmAnswer("unused", False, [])),
        )

        nodes = set(graph.compiled.get_graph().nodes)

        self.assertTrue(
            {
                RETRIEVE_NODE,
                GENERATE_ANSWER_NODE,
                FINALIZE_ANSWER_NODE,
                NO_ANSWER_NODE,
            }
            <= nodes
        )

    def test_no_context_returns_no_answer_without_calling_llm(self) -> None:
        llm = FakeLlm(LlmAnswer("unused", True, ["chunk-1"]))
        graph = RagGraph(retriever=FakeRetriever([]), llm=llm)

        answer = graph.ask("What is dropout?")

        self.assertFalse(answer.has_answer)
        self.assertEqual(answer.text, NO_ANSWER)
        self.assertEqual(answer.chunks, [])
        self.assertEqual(llm.calls, 0)

    def test_answer_keeps_only_cited_chunks(self) -> None:
        chunks = [
            Chunk(id="chunk-1", text="Dropout text", title="Dropout"),
            Chunk(id="chunk-2", text="Other text", title="Other"),
        ]
        llm = FakeLlm(LlmAnswer("Dropout is regularization.", True, ["chunk-1"]))
        graph = RagGraph(retriever=FakeRetriever(chunks), llm=llm)

        answer = graph.ask("What is dropout?")

        self.assertTrue(answer.has_answer)
        self.assertEqual(answer.text, "Dropout is regularization.")
        self.assertEqual([chunk.id for chunk in answer.chunks], ["chunk-1"])

    def test_llm_no_answer_routes_to_fallback(self) -> None:
        chunks = [Chunk(id="chunk-1", text="Some text", title="Some title")]
        llm = FakeLlm(LlmAnswer("", False, []))
        graph = RagGraph(retriever=FakeRetriever(chunks), llm=llm)

        answer = graph.ask("Unknown question")

        self.assertEqual(llm.calls, 1)
        self.assertFalse(answer.has_answer)
        self.assertEqual(answer.text, NO_ANSWER)


if __name__ == "__main__":
    unittest.main()
