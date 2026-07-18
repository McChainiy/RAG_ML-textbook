#!/usr/bin/env python3
"""Index prepared chunk JSONL into local Qdrant."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


DEFAULT_CHUNKS = Path("data/processed/ml-textbook/chunks/d2l-pdf-chunks.jsonl")
DEFAULT_QDRANT_PATH = Path("data/vector/qdrant")
DEFAULT_COLLECTION = "rag_ml_textbook"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Index D2L chunks into Qdrant.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--recreate", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment or .env")

    chunks = read_chunks(args.chunks, limit=args.limit)
    if not chunks:
        raise RuntimeError(f"No chunks found in {args.chunks}")

    openai = OpenAI(api_key=api_key)
    qdrant = QdrantClient(path=str(args.qdrant_path))
    try:
        for start in range(0, len(chunks), args.batch_size):
            batch = chunks[start : start + args.batch_size]
            vectors = embed(
                openai,
                args.embedding_model,
                [chunk["text"] for chunk in batch],
            )
            if start == 0:
                ensure_collection(
                    qdrant,
                    args.collection,
                    len(vectors[0]),
                    args.recreate,
                )
            qdrant.upsert(
                collection_name=args.collection,
                points=[
                    models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
                        vector=vector,
                        payload=payload(chunk),
                    )
                    for chunk, vector in zip(batch, vectors, strict=True)
                ],
            )
            print(f"Indexed {start + len(batch)}/{len(chunks)} chunks")
    finally:
        qdrant.close()

    return 0


def read_chunks(path: Path, *, limit: int | None) -> list[dict]:
    chunks: list[dict] = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            if item.get("text"):
                chunks.append(item)
            if limit and len(chunks) >= limit:
                break
    return chunks


def embed(client: OpenAI, model: str, text: str | list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=model, input=text)
    return [list(item.embedding) for item in response.data]


def ensure_collection(
    client: QdrantClient,
    name: str,
    vector_size: int,
    recreate: bool,
) -> None:
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )


def payload(chunk: dict) -> dict:
    metadata = chunk.get("metadata") or {}
    return {
        "chunk_id": chunk["chunk_id"],
        "document_id": chunk["document_id"],
        "article_id": chunk.get("article_id"),
        "title": chunk.get("title"),
        "section_path": chunk.get("section_path", []),
        "page_start": chunk.get("page_start"),
        "page_end": chunk.get("page_end"),
        "source_name": chunk.get("source_name"),
        "source_url": chunk.get("source_url"),
        "source_revision": chunk.get("source_revision"),
        "license": chunk.get("license"),
        "license_url": chunk.get("license_url"),
        "code_license_url": chunk.get("code_license_url"),
        "word_count": metadata.get("word_count"),
        "text_hash": metadata.get("text_hash"),
        "text": chunk["text"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
