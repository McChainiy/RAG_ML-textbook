from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.llm.openai_client import parse_llm_answer


class OpenAIClientTests(unittest.TestCase):
    def test_parse_llm_json_filters_unknown_citations(self) -> None:
        answer = parse_llm_answer(
            '{"has_answer": true, "answer": "Dropout is regularization.", '
            '"citations": ["chunk-1", "unknown"]}',
            allowed_ids={"chunk-1"},
        )

        self.assertTrue(answer.has_answer)
        self.assertEqual(answer.text, "Dropout is regularization.")
        self.assertEqual(answer.citations, ["chunk-1"])

    def test_parse_invalid_json_returns_no_answer(self) -> None:
        answer = parse_llm_answer("Dropout is regularization.", allowed_ids=set())

        self.assertFalse(answer.has_answer)
        self.assertEqual(answer.text, "")
        self.assertEqual(answer.citations, [])


if __name__ == "__main__":
    unittest.main()
