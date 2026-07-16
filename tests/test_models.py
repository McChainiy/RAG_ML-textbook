from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.models import Chunk


@dataclass
class FakePoint:
    id: str
    score: float
    payload: dict


class ModelsTests(unittest.TestCase):
    def test_chunk_from_qdrant_payload(self) -> None:
        point = FakePoint(
            id="point-id",
            score=0.8,
            payload={
                "chunk_id": "chunk-1",
                "text": "Some text",
                "title": "Dropout",
                "article_id": "5.6.0",
                "page_start": 200,
                "page_end": 201,
                "source_url": "https://d2l.ai/",
            },
        )

        chunk = Chunk.from_qdrant(point)

        self.assertIsNotNone(chunk)
        assert chunk is not None
        self.assertEqual(chunk.id, "chunk-1")
        self.assertIn("article 5.6.0", chunk.source_line())
        self.assertIn("pages 200-201", chunk.source_line())


if __name__ == "__main__":
    unittest.main()
