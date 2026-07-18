#!/usr/bin/env python3
"""Add BM25 sparse vectors to an existing local Qdrant collection."""

from __future__ import annotations

import argparse
from pathlib import Path

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models


DEFAULT_QDRANT_PATH = Path("data/vector/qdrant")
DEFAULT_COLLECTION = "rag_ml_textbook"
MODEL_NAME = "Qdrant/bm25"
SPARSE_FIELDS = {
    "title_bm25": "title",
    "section_path_bm25": "section_path",
    "text_bm25": "text",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add FastEmbed BM25 vectors without rebuilding dense vectors."
    )
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    qdrant = QdrantClient(path=str(args.qdrant_path))
    try:
        if not qdrant.collection_exists(args.collection):
            raise RuntimeError(f"Collection {args.collection!r} does not exist")

        ensure_sparse_fields(qdrant, args.collection)
        model = SparseTextEmbedding(model_name=MODEL_NAME)
        indexed = 0
        offset = None

        while True:
            points, offset = qdrant.scroll(
                collection_name=args.collection,
                limit=args.batch_size,
                offset=offset,
                with_payload=list(SPARSE_FIELDS.values()),
                with_vectors=False,
            )
            if not points:
                break

            qdrant.update_vectors(
                collection_name=args.collection,
                points=build_updates(points, model, args.batch_size),
                wait=True,
            )
            indexed += len(points)
            print(f"Indexed BM25 vectors for {indexed} points")

            if offset is None:
                break
    finally:
        qdrant.close()

    print(f"Done: {indexed} points, fields: {', '.join(SPARSE_FIELDS)}")
    return 0


def ensure_sparse_fields(client: QdrantClient, collection: str) -> None:
    config = client.get_collection(collection).config.params.sparse_vectors or {}
    for vector_name in SPARSE_FIELDS:
        if vector_name in config:
            continue
        client.create_vector_name(
            collection_name=collection,
            vector_name=vector_name,
            vector_name_config=models.SparseVectorNameConfig(
                sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF)
            ),
            wait=True,
        )


def build_updates(
    points: list,
    model: SparseTextEmbedding,
    batch_size: int,
) -> list[models.PointVectors]:
    vectors_by_id: dict = {point.id: {} for point in points}

    for vector_name, payload_field in SPARSE_FIELDS.items():
        items = [
            (point.id, payload_text(point.payload or {}, payload_field))
            for point in points
        ]
        items = [(point_id, text) for point_id, text in items if text]
        if not items:
            continue

        embeddings = model.embed(
            [text for _, text in items],
            batch_size=batch_size,
        )
        for (point_id, _), embedding in zip(items, embeddings, strict=True):
            vectors_by_id[point_id][vector_name] = models.SparseVector(
                indices=embedding.indices.tolist(),
                values=embedding.values.tolist(),
            )

    return [
        models.PointVectors(id=point_id, vector=vectors)
        for point_id, vectors in vectors_by_id.items()
        if vectors
    ]


def payload_text(payload: dict, field: str) -> str:
    value = payload.get(field)
    if isinstance(value, list):
        return " > ".join(str(part) for part in value)
    return str(value or "")


if __name__ == "__main__":
    raise SystemExit(main())
