from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.ingestion import ChunkSettings, split_text
from rag_bot.ingestion.chunking import make_chunk


class ChunkingTests(unittest.TestCase):
    def test_short_text_stays_one_chunk(self) -> None:
        text = "A short article about objective functions."

        chunks = split_text(text, ChunkSettings(max_words=20, overlap_words=5))

        self.assertEqual(chunks, [text])

    def test_long_text_uses_overlap(self) -> None:
        text = " ".join(f"word{i}" for i in range(30))

        chunks = split_text(text, ChunkSettings(max_words=10, overlap_words=2))

        self.assertEqual(len(chunks), 4)
        self.assertTrue(chunks[1].startswith("word8 word9"))

    def test_make_chunk_preserves_source_fields(self) -> None:
        article = {
            "id": "d2l-article-1.2.3",
            "article_id": "1.2.3",
            "title": "Objective Functions",
            "section_path": ["1 Introduction", "1.2 Key Components"],
            "source_url": "https://github.com/d2l-ai/d2l-en",
            "page_start": 44,
            "page_end": 45,
            "text": "example text",
            "metadata": {"text_hash": "source-hash"},
        }

        chunk = make_chunk(
            article,
            "example text",
            index=1,
            total=1,
            settings=ChunkSettings(max_words=10, overlap_words=2),
        )

        self.assertEqual(chunk["chunk_id"], "d2l-chunk-1.2.3-0001")
        self.assertEqual(chunk["document_id"], "d2l-article-1.2.3")
        self.assertEqual(chunk["page_start"], 44)
        self.assertEqual(chunk["metadata"]["source_text_hash"], "source-hash")


if __name__ == "__main__":
    unittest.main()
