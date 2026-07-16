from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.retrieval.qdrant_retriever import QdrantRetriever


class FakeEmbeddingClient:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


@dataclass
class FakePoint:
    id: str
    score: float
    payload: dict


class FakeQueryResponse:
    def __init__(self, points: list[FakePoint]) -> None:
        self.points = points


class FakeQdrantClient:
    def __init__(self, points: list[FakePoint]) -> None:
        self.points = points
        self.last_query: list[float] | None = None

    def query_points(
        self,
        *,
        collection_name: str,
        query: list[float],
        limit: int,
        with_payload: bool,
    ) -> FakeQueryResponse:
        self.last_query = query
        return FakeQueryResponse(self.points[:limit])


class QdrantRetrieverTests(unittest.TestCase):
    def test_retrieves_payload_text_above_threshold(self) -> None:
        point = FakePoint(
            id="point-1",
            score=0.76,
            payload={
                "chunk_id": "d2l-chunk-5.6.0-0001",
                "text": "Dropout randomly disables hidden units.",
                "title": "Dropout",
            },
        )
        client = FakeQdrantClient([point])
        retriever = QdrantRetriever(
            embedding_client=FakeEmbeddingClient(),
            client=client,
            score_threshold=0.2,
        )

        chunks = retriever.retrieve("What is dropout?")

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "d2l-chunk-5.6.0-0001")
        self.assertEqual(chunks[0].payload["title"], "Dropout")
        self.assertEqual(client.last_query, [0.1, 0.2, 0.3])

    def test_filters_low_scores(self) -> None:
        client = FakeQdrantClient(
            [
                FakePoint(
                    id="point-1",
                    score=0.1,
                    payload={"chunk_id": "chunk-1", "text": "Weak match."},
                )
            ]
        )
        retriever = QdrantRetriever(
            embedding_client=FakeEmbeddingClient(),
            client=client,
            score_threshold=0.2,
        )

        self.assertEqual(retriever.retrieve("question"), [])


if __name__ == "__main__":
    unittest.main()
