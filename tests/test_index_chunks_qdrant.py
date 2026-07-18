from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "index_chunks_qdrant.py"
SPEC = importlib.util.spec_from_file_location("index_chunks_qdrant", SCRIPT)
assert SPEC and SPEC.loader
indexer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(indexer)


class IndexChunksTests(unittest.TestCase):
    def test_payload_preserves_source_attribution(self) -> None:
        chunk = {
            "chunk_id": "chunk-1",
            "document_id": "article-1",
            "text": "Chunk text",
            "source_name": "Dive into Deep Learning",
            "source_url": "https://github.com/d2l-ai/d2l-en",
            "source_revision": "pdf_sha256:test",
            "license": "CC BY-SA 4.0",
            "license_url": "https://example.com/license",
            "code_license_url": "https://example.com/code-license",
        }

        result = indexer.payload(chunk)

        self.assertEqual(result["source_name"], chunk["source_name"])
        self.assertEqual(result["source_revision"], chunk["source_revision"])
        self.assertEqual(result["license"], chunk["license"])
        self.assertEqual(result["license_url"], chunk["license_url"])
        self.assertEqual(result["code_license_url"], chunk["code_license_url"])


if __name__ == "__main__":
    unittest.main()
