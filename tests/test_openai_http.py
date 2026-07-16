from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_bot.llm.openai_http import parse_answer_json


class OpenAIHttpTests(unittest.TestCase):
    def test_parse_grounded_answer_json(self) -> None:
        answer = parse_answer_json(
            '{"has_answer": true, "answer": "Dropout regularizes models.", '
            '"citations": ["chunk-1"]}'
        )

        self.assertTrue(answer.has_answer)
        self.assertEqual(answer.answer, "Dropout regularizes models.")
        self.assertEqual(answer.citations, ["chunk-1"])

    def test_parse_plain_text_fallback(self) -> None:
        answer = parse_answer_json("Plain answer")

        self.assertTrue(answer.has_answer)
        self.assertEqual(answer.answer, "Plain answer")
        self.assertEqual(answer.citations, [])


if __name__ == "__main__":
    unittest.main()
