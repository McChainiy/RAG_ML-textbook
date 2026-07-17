from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pdf_to_articles_chunks.py"
SPEC = importlib.util.spec_from_file_location("pdf_to_articles_chunks", SCRIPT)
assert SPEC and SPEC.loader
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class PdfPipelineTests(unittest.TestCase):
    def test_build_articles_uses_body_headings_not_toc_entries(self) -> None:
        lines = [
            "Contents",
            "1 Introduction 1",
            "1.1 A Motivating Example 4",
            "1.2 Key Components 6",
            "1 Introduction",
            "1.1 A Motivating Example",
            "First article text.",
            "1.2 Key Components",
            "Section overview.",
            "1.2.1 Data",
            "Data article text.",
            "References",
            "Should be ignored.",
        ]

        articles = pipeline.build_articles(
            lines,
            source_revision="pdf_sha256:test",
            source_file="data/raw/ml-textbook/d2l-en-mxnet.pdf",
        )

        self.assertEqual(
            [item["article_id"] for item in articles],
            ["1.1.0", "1.2.0", "1.2.1"],
        )
        self.assertEqual(articles[0]["title"], "A Motivating Example")
        self.assertEqual(
            articles[-1]["section_path"],
            ["1 Introduction", "1.2 Key Components", "1.2.1 Data"],
        )
        self.assertNotIn("page_start", articles[0])
        self.assertNotIn("source_pages", articles[0])

    def test_split_text_uses_overlap(self) -> None:
        text = " ".join(f"word{i}" for i in range(12))

        chunks = pipeline.split_text(text, max_words=5, overlap_words=2)

        self.assertEqual(
            chunks,
            [
                "word0 word1 word2 word3 word4",
                "word3 word4 word5 word6 word7",
                "word6 word7 word8 word9 word10",
                "word9 word10 word11",
            ],
        )

    def test_make_chunk_omits_page_fields(self) -> None:
        article = {
            "id": "d2l-article-1.2.1",
            "article_id": "1.2.1",
            "title": "Data",
            "section_path": ["1 Introduction", "1.2 Key Components", "1.2.1 Data"],
            "source_name": "Dive into Deep Learning",
            "source_url": "https://github.com/d2l-ai/d2l-en",
            "source_file": "data/raw/ml-textbook/d2l-en-mxnet.pdf",
            "source_type": "pdf_article",
            "source_revision": "pdf_sha256:test",
            "language": "en",
            "license": "CC BY-SA 4.0",
            "license_url": "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE",
            "code_license_url": "https://github.com/d2l-ai/d2l-en/blob/master/LICENSE-SAMPLECODE",
            "metadata": {"text_hash": "source-hash", "word_count": 3},
        }

        chunk = pipeline.make_chunk(article, "chunk text", 1, 1, 900, 120)

        self.assertEqual(chunk["chunk_id"], "d2l-chunk-1.2.1-0001")
        self.assertEqual(chunk["metadata"]["source_text_hash"], "source-hash")
        self.assertNotIn("page_start", chunk)
        self.assertNotIn("page_end", chunk)
        self.assertNotIn("source_pages", chunk)


if __name__ == "__main__":
    unittest.main()
