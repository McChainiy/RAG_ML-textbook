"""Qdrant-backed retriever for already indexed D2L chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rag_bot.retrieval.contracts import RetrievedChunk, Retriever


DEFAULT_QDRANT_PATH = Path("data/vector/qdrant")
DEFAULT_COLLECTION = "rag_ml_textbook"


class EmbeddingClient(Protocol):
    def embed_query(self, text: str) -> list[float]:
        """Embed one query string."""


@dataclass
class QdrantRetriever(Retriever):
    """Retrieve nearest chunks from a local or remote Qdrant collection."""

    embedding_client: EmbeddingClient
    collection: str = DEFAULT_COLLECTION
    path: Path | None = DEFAULT_QDRANT_PATH
    url: str | None = None
    api_key: str | None = None
    top_k: int = 5
    score_threshold: float | None = 0.2
    client: Any | None = None

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        vector = self.embedding_client.embed_query(question)
        points = query_points(
            client=self._client(),
            collection=self.collection,
            vector=vector,
            limit=self.top_k,
        )

        chunks: list[RetrievedChunk] = []
        for point in points:
            score = float(getattr(point, "score", 0.0))
            if self.score_threshold is not None and score < self.score_threshold:
                continue

            payload = dict(getattr(point, "payload", None) or {})
            text = str(payload.get("text") or "").strip()
            if not text:
                continue

            chunk_id = str(payload.get("chunk_id") or getattr(point, "id", ""))
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    score=score,
                    payload=payload,
                )
            )
        return chunks

    def _client(self) -> Any:
        if self.client is not None:
            return self.client
        self.client = create_qdrant_client(
            path=self.path,
            url=self.url,
            api_key=self.api_key,
        )
        return self.client


def create_qdrant_client(
    *,
    path: Path | None,
    url: str | None,
    api_key: str | None,
) -> Any:
    try:
        from qdrant_client import QdrantClient
    except ImportError as error:
        raise RuntimeError(
            "Missing dependency: qdrant-client. Run the CLI in the same "
            "environment that was used for indexing, or add qdrant-client."
        ) from error

    if path is not None:
        return QdrantClient(path=str(path))
    if url:
        return QdrantClient(url=url, api_key=api_key)
    raise ValueError("Either Qdrant path or URL must be provided")


def query_points(
    *,
    client: Any,
    collection: str,
    vector: list[float],
    limit: int,
) -> list[Any]:
    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=collection,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        return list(getattr(response, "points", response))

    return list(
        client.search(
            collection_name=collection,
            query_vector=vector,
            limit=limit,
            with_payload=True,
        )
    )
