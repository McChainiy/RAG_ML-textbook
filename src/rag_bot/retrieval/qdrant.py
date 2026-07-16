"""Qdrant retrieval over already indexed chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from rag_bot.models import Chunk


class QdrantRetriever:
    """Embeds a question and returns the nearest chunks from Qdrant."""

    def __init__(
        self,
        *,
        embedder: Any,
        collection: str = "rag_ml_textbook",
        path: Path | None = Path("data/vector/qdrant"),
        url: str | None = None,
        api_key: str | None = None,
        top_k: int = 5,
        min_score: float = 0.2,
        client: Any | None = None,
    ) -> None:
        self.embedder = embedder
        self.collection = collection
        self.top_k = top_k
        self.min_score = min_score
        self.client = client or (
            QdrantClient(path=str(path))
            if path
            else QdrantClient(url=url, api_key=api_key)
        )

    def search(self, question: str) -> list[Chunk]:
        points = self._query(self.embedder.embed(question))
        chunks = [Chunk.from_qdrant(point) for point in points]
        return [
            chunk
            for chunk in chunks
            if chunk is not None
            and chunk.score is not None
            and chunk.score >= self.min_score
        ]

    def _query(self, vector: list[float]) -> list[Any]:
        if hasattr(self.client, "query_points"):
            result = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=self.top_k,
                with_payload=True,
            )
            return list(result.points)

        return list(
            self.client.search(
                collection_name=self.collection,
                query_vector=vector,
                limit=self.top_k,
                with_payload=True,
            )
        )
