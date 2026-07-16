from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "chunk_d2l_articles.py"
SPEC = importlib.util.spec_from_file_location("chunk_d2l_articles", SCRIPT_PATH)
assert SPEC is not None
chunker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = chunker
SPEC.loader.exec_module(chunker)


def sample_article(text: str) -> dict:
    return {
        "id": "d2l-article-1.2.3",
        "article_id": "1.2.3",
        "title": "Objective Functions",
        "major_id": "1",
        "major_title": "Introduction",
        "section_id": "1.2",
        "section_title": "Key Components",
        "section_path": [
            "1 Introduction",
            "1.2 Key Components",
            "1.2.3 Objective Functions",
        ],
        "source_name": "Dive into Deep Learning",
        "source_url": "https://github.com/d2l-ai/d2l-en",
        "source_file": "data/raw/ml-textbook/d2l-en-mxnet.pdf",
        "source_type": "pdf_article",
        "source_revision": "pdf_sha256:test",
        "language": "en",
        "license": "CC BY-SA 4.0",
        "license_url": "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE",
        "code_license_url": "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE-SAMPLECODE",
        "page_start": 44,
        "page_end": 45,
        "source_pages": [44, 45],
        "text": text,
        "metadata": {"text_hash": "source-hash", "word_count": chunker.count_words(text)},
    }


class ChunkD2LArticlesTests(unittest.TestCase):
    def test_short_article_stays_single_chunk(self) -> None:
        article = sample_article("A short paragraph about models and objective functions.")

        chunks = chunker.split_article_into_chunks(
            article,
            max_words=50,
            overlap_words=10,
            min_words=5,
        )

        self.assertEqual(chunks, [article["text"]])

    def test_long_article_splits_and_preserves_metadata(self) -> None:
        text = "\n\n".join(
            [
                " ".join(f"alpha{i}_{j}" for j in range(20))
                for i in range(6)
            ]
        )
        article = sample_article(text)

        chunks = chunker.split_article_into_chunks(
            article,
            max_words=50,
            overlap_words=10,
            min_words=5,
        )
        records = [
            chunker.make_chunk_record(
                article,
                chunk_text=chunk,
                chunk_index=index,
                chunk_count=len(chunks),
                max_words=50,
                overlap_words=10,
            )
            for index, chunk in enumerate(chunks, start=1)
        ]

        self.assertGreater(len(records), 1)
        self.assertTrue(
            all(record["document_id"] == article["id"] for record in records)
        )
        self.assertTrue(
            all(record["section_path"] == article["section_path"] for record in records)
        )
        self.assertEqual(records[0]["chunk_id"], "d2l-chunk-1.2.3-0001")
        self.assertEqual(records[1]["metadata"]["chunking"]["overlap_words"], 10)


if __name__ == "__main__":
    unittest.main()
