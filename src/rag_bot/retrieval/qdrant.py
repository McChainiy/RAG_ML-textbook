"""Qdrant retrieval over already indexed chunks."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from rag_bot.models import Chunk


ARTICLE_ID_RE = re.compile(
    r"""
    (?:
        (?<![A-Za-z0-9])
        (?P<num_a>\d{1,2})
        [\s.\-_]+
        (?P<num_b>\d{1,2})
        [\s.\-_]+
        (?P<num_c>\d{1,2})
        (?![A-Za-z0-9])
    )
    |
    (?:
        (?<![A-Za-z0-9])
        (?P<app>[A-Z])
        [.\-_]+
        (?P<app_b>\d{1,2})
        [.\-_]+
        (?P<app_c>\d{1,2})
        (?![A-Za-z0-9])
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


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

    def search_embeddings(self, question: str) -> list[Chunk]:
        points = self._query(self.embedder.embed(question))
        chunks = [Chunk.from_qdrant(point) for point in points]
        return [
            chunk
            for chunk in chunks
            if chunk is not None
            and chunk.score is not None
            and chunk.score >= self.min_score
        ]

    def extract_article_id(self, text: str) -> str | None:
        match = ARTICLE_ID_RE.search(text)
        if not match:
            return None

        if match.group("num_a"):
            return (
                f"{int(match.group('num_a'))}."
                f"{int(match.group('num_b'))}."
                f"{int(match.group('num_c'))}"
            )

        return (
            f"{match.group('app').upper()}."
            f"{int(match.group('app_b'))}."
            f"{int(match.group('app_c'))}"
        )

    def search_keywords(self, question: str) -> list[Chunk]:
        chunks = []
        article_id = self.extract_article_id(question)
        print(article_id)
        if article_id:
            article_id_filter = Filter(
                must=[
                    FieldCondition(
                        key="article_id",
                        match=MatchValue(value=article_id),
                    )
                ]
            )
            points, _ = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=article_id_filter,
                with_payload=True,
                limit=self.top_k,
            )
            chunks += [
                replace(chunk, score=1.0)
                for point in points
                if (chunk := Chunk.from_qdrant(point)) is not None
            ]
        return chunks

    def search(self, question: str) -> list[Chunk]:
        chunks_emb = self.search_embeddings(question)
        chunks_kw = self.search_keywords(question)

        res = []
        seen = set()
        for chunk in chunks_kw + chunks_emb:
            if chunk.id in seen:
                continue
            seen.add(chunk.id)
            res.append(chunk)

        return res[:self.top_k]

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
