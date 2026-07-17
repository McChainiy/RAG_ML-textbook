from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.retrieval.qdrant import QdrantRetriever


class FakeEmbedder:
    def embed(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


@dataclass
class FakePoint:
    id: str
    payload: dict
    score: float | None = None


@dataclass
class FakeSparseEmbedding:
    indices: list[int]
    values: list[float]


class FakeBm25:
    def query_embed(self, text: str):
        yield FakeSparseEmbedding(indices=[10, 20], values=[1.0, 1.0])


class EmptyBm25:
    def query_embed(self, text: str):
        yield FakeSparseEmbedding(indices=[], values=[])


class FakeClient:
    def __init__(self) -> None:
        self.dense_points: list[FakePoint] = []
        self.keyword_points: list[FakePoint] = []
        self.keyword_query: dict = {}

    def scroll(self, **kwargs):
        return [
            point("chunk-20.1.2", "20.1.2", "Generator", "Generator text")
        ], None

    def query_points(self, **kwargs):
        if kwargs.get("using") == "title_bm25":
            self.keyword_query = kwargs
            points = self.keyword_points
        else:
            points = self.dense_points
        return type("Result", (), {"points": points})()


def point(
    chunk_id: str,
    article_id: str,
    title: str,
    text: str,
    score: float | None = None,
) -> FakePoint:
    return FakePoint(
        id=chunk_id,
        payload={
            "chunk_id": chunk_id,
            "article_id": article_id,
            "title": title,
            "text": text,
        },
        score=score,
    )


class QdrantRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeClient()
        self.retriever = QdrantRetriever(
            embedder=FakeEmbedder(),
            client=self.client,
            bm25=FakeBm25(),
        )

    def test_extract_article_id_from_common_forms(self) -> None:
        cases = {
            "What is 20.1.2 about?": "20.1.2",
            "What was chapter 20.1.2 about?": "20.1.2",
            "show article 12 5 1": "12.5.1",
            "show article 12-5-1": "12.5.1",
            "show article 12_5_1": "12.5.1",
            "appendix A.1.3": "A.1.3",
        }

        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.retriever.extract_article_id(text), expected)

    def test_extract_article_id_does_not_capture_previous_word_letter(self) -> None:
        self.assertNotEqual(
            self.retriever.extract_article_id("What is 20.1.2 about?"),
            "S.20.1",
        )
        self.assertNotEqual(
            self.retriever.extract_article_id("What was chapter 20.1.2 about?"),
            "R.20.1",
        )

    def test_article_search_keeps_exact_matches_without_qdrant_score(self) -> None:
        chunks = self.retriever.search_article_num("What is 20.1.2 about?")

        self.assertEqual([chunk.article_id for chunk in chunks], ["20.1.2"])
        self.assertEqual(chunks[0].score, 1.0)

    def test_keyword_search_keeps_best_chunk_per_article(self) -> None:
        self.client.keyword_points = [
            point("a-1", "A.1.1", "Computer Vision", "First", 35.0),
            point("a-2", "A.1.1", "Computer Vision", "Second", 34.0),
            point("b-1", "B.1.1", "Vision Systems", "Third", 24.0),
        ]

        chunks = self.retriever.search_keywords("What is computer vision?")

        self.assertEqual([chunk.id for chunk in chunks], ["a-1", "b-1"])
        self.assertEqual(self.client.keyword_query["using"], "title_bm25")
        self.assertEqual(self.client.keyword_query["limit"], 50)

    def test_keyword_search_skips_query_without_terms(self) -> None:
        self.retriever.bm25 = EmptyBm25()

        self.assertEqual(self.retriever.search_keywords("what is it"), [])
        self.assertEqual(self.client.keyword_query, {})

    def test_rrf_uses_title_as_article_boost(self) -> None:
        self.client.keyword_points = [
            point("a-title", "A.1.1", "Computer Vision", "First", 35.0),
            point("b-title", "B.1.1", "Vision Systems", "Second", 24.0),
        ]
        self.client.dense_points = [
            point("c-dense", "C.1.1", "Images", "Third", 0.9),
            point("a-dense", "A.1.1", "Computer Vision", "Relevant", 0.8),
        ]

        chunks = self.retriever.search("What is computer vision?")

        self.assertEqual(chunks[0].id, "a-dense")
        self.assertTrue(all(chunk.score is not None for chunk in chunks))
        self.assertEqual(
            [chunk.score for chunk in chunks],
            sorted((chunk.score for chunk in chunks), reverse=True),
        )


if __name__ == "__main__":
    unittest.main()
