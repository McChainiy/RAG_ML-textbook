"""Qdrant retrieval over already indexed chunks."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, SparseVector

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

RRF_K = 60
ARTICLE_ID_WEIGHT = 3.0
TITLE_WEIGHT = 2.0
DENSE_WEIGHT = 1.0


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
        bm25: Any | None = None,
    ) -> None:
        self.embedder = embedder
        self.collection = collection
        self.top_k = top_k
        self.candidate_k = max(top_k * 10, 50)
        self.min_score = min_score
        self.bm25 = bm25 or SparseTextEmbedding("Qdrant/bm25")
        self.client = client or (
            QdrantClient(path=str(path))
            if path
            else QdrantClient(url=url, api_key=api_key)
        )

    def search_embeddings(self, question: str) -> list[Chunk]:
        points = self._query(self.embedder.embed(question), self.candidate_k)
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

    def search_article_num(self, question: str) -> list[Chunk]:
        chunks = []
        article_id = self.extract_article_id(question)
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

    def search_keywords(self, question: str) -> list[Chunk]:
        embedding = next(self.bm25.query_embed(question))
        if not len(embedding.indices):
            return []

        query_vector = SparseVector(
            indices=[int(value) for value in embedding.indices],
            values=[float(value) for value in embedding.values],
        )

        result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            using="title_bm25",
            limit=self.candidate_k,
            with_payload=True,
        )

        best_by_article: dict[str, Chunk] = {}
        for point in result.points:
            chunk = Chunk.from_qdrant(point)
            if chunk is None:
                continue
            key = chunk.article_id or chunk.id
            current = best_by_article.get(key)
            if current is None or (chunk.score or 0) > (current.score or 0):
                best_by_article[key] = chunk

        return sorted(
            best_by_article.values(),
            key=lambda chunk: chunk.score or 0,
            reverse=True,
        )

    def search(self, question: str) -> list[Chunk]:
        chunks_emb = self.search_embeddings(question)
        chunks_an = self.search_article_num(question)
        chunks_kw = self.search_keywords(question)

        print(len(chunks_emb), len(chunks_an), len(chunks_kw))
        rrf_res = self._rrf(
            (chunks_an, ARTICLE_ID_WEIGHT, article_key),
            (chunks_kw, TITLE_WEIGHT, article_key),
            (chunks_emb, DENSE_WEIGHT, chunk_key),
        )
        print(rrf_res)
        return rrf_res

    def _rrf(
        self,
        *rankings: tuple[list[Chunk], float, Callable[[Chunk], str]],
    ) -> list[Chunk]:
        candidates = {
            chunk.id: chunk
            for chunks, _, _ in rankings
            for chunk in chunks
        }
        rank_maps = []
        for chunks, weight, key in rankings:
            ranks = {}
            for rank, chunk in enumerate(chunks, start=1):
                ranks.setdefault(key(chunk), rank)
            rank_maps.append((ranks, weight, key))

        results = []
        for chunk in candidates.values():
            score = sum(
                weight / (RRF_K + rank)
                for ranks, weight, key in rank_maps
                if (rank := ranks.get(key(chunk))) is not None
            )
            results.append(replace(chunk, score=score))

        return sorted(results, key=lambda chunk: chunk.score or 0, reverse=True)[
            : self.top_k
        ]

    def _query(self, vector: list[float], limit: int) -> list[Any]:
        if hasattr(self.client, "query_points"):
            result = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=limit,
                with_payload=True,
            )
            return list(result.points)

        return list(
            self.client.search(
                collection_name=self.collection,
                query_vector=vector,
                limit=limit,
                with_payload=True,
            )
        )


def article_key(chunk: Chunk) -> str:
    return chunk.article_id or chunk.id


def chunk_key(chunk: Chunk) -> str:
    return chunk.id
