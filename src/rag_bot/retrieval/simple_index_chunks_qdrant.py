"""Simple chunk indexing script for Qdrant.

Run from the project root:

    uv run python src/rag_bot/retrieval/simple_index_chunks_qdrant.py

This is a deliberately small version of the indexer. It does not accept command
line arguments. Edit the constants below if you want to change paths, model, or
collection name.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient, models


CHUNKS_FILE = Path("data/processed/ml-textbook/chunks/d2l-pdf-chunks.jsonl")
# QDRANT_URL = "http://localhost:6333"
QDRANT_PATH = "data/vector/qdrant"
COLLECTION_NAME = "rag_ml_textbook"
EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 64


def read_chunks() -> list[dict]:
    """Read prepared text chunks from JSONL.

    JSONL means "one JSON object per line". In our file, every line is one text
    chunk with its own `chunk_id`, `text`, article metadata, page numbers, and
    chunking metadata.
    """

    chunks = []
    with CHUNKS_FILE.open(encoding="utf-8") as file:
        for line in file:
            chunk = json.loads(line)
            if chunk.get("text"):
                chunks.append(chunk)
    return chunks


def make_payload(chunk: dict) -> dict:
    """Build metadata stored next to the vector in Qdrant.

    The vector itself is only a list of numbers. It is good for similarity
    search, but not useful for citations. Payload is the readable metadata that
    comes back with search results: title, section, pages, license, and the text
    that we will pass to the LLM as retrieved context.
    """

    metadata = chunk["metadata"]
    chunking = metadata["chunking"]

    return {
        "chunk_id": chunk["chunk_id"],
        "document_id": chunk["document_id"],
        "article_id": chunk["article_id"],
        "title": chunk["title"],
        "section_path": chunk["section_path"],
        "page_start": chunk["page_start"],
        "page_end": chunk["page_end"],
        "source_pages": chunk["source_pages"],
        "source_name": chunk["source_name"],
        "source_url": chunk["source_url"],
        "source_file": chunk["source_file"],
        "source_revision": chunk["source_revision"],
        "license": chunk["license"],
        "license_url": chunk["license_url"],
        "word_count": metadata["word_count"],
        "text_hash": metadata["text_hash"],
        "contains_code": metadata["contains_code"],
        "chunk_index": chunk["chunk_index"],
        "chunk_count": chunk["chunk_count"],
        "chunking_strategy": chunking["strategy"],
        "text": chunk["text"],
    }


def point_id(chunk_id: str) -> str:
    """Create a stable Qdrant point id from our string chunk id.

    Qdrant point ids must be integers or UUIDs. Our ids look like
    `d2l-chunk-12.1.0-0001`, so we convert them to deterministic UUIDs. The
    same chunk always gets the same UUID, which makes repeated indexing safe:
    Qdrant updates the old point instead of creating a duplicate.
    """

    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def recreate_collection(client: QdrantClient, vector_size: int) -> None:
    """Create a fresh Qdrant collection with the right vector size.

    A collection is like a table for vectors. The vector size must match the
    embedding model. `text-embedding-3-small` returns 1536-dimensional vectors,
    but we still detect the size from the first embedding so the code stays
    correct if the model changes later.
    """

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )


def upload_batch(client: QdrantClient, chunks: list[dict], vectors: list[list[float]]) -> None:
    """Send one batch of vectors and payloads to Qdrant."""

    points = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        points.append(
            models.PointStruct(
                id=point_id(chunk["chunk_id"]),
                vector=vector,
                payload=make_payload(chunk),
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)


def main() -> None:
    load_dotenv()

    api_key = os.environ.get("API_KEY")
    if not api_key:
        raise RuntimeError("API_KEY is missing in .env")

    chunks = read_chunks()
    print(f"Loaded {len(chunks)} chunks")

    embedder = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
    )
    qdrant = QdrantClient(path=QDRANT_PATH)

    first_batch = chunks[:BATCH_SIZE]
    first_vectors = embedder.embed_documents([chunk["text"] for chunk in first_batch])

    recreate_collection(qdrant, vector_size=len(first_vectors[0]))
    upload_batch(qdrant, first_batch, first_vectors)
    print(f"Indexed {len(first_batch)}/{len(chunks)} chunks")

    for start in range(BATCH_SIZE, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectors = embedder.embed_documents([chunk["text"] for chunk in batch])
        upload_batch(qdrant, batch, vectors)
        print(f"Indexed {start + len(batch)}/{len(chunks)} chunks")


if __name__ == "__main__":
    main()
