from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "generate_synthetic_questions.py"
SPEC = importlib.util.spec_from_file_location("generate_synthetic_questions", SCRIPT)
assert SPEC is not None
generator = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = generator
SPEC.loader.exec_module(generator)


class SyntheticQuestionGeneratorTests(unittest.TestCase):
    def test_article_items_convert_section_ids_to_article_ids(self) -> None:
        toc = {
            "1": "Introduction",
            "1.1": "A Motivating Example",
            "1.1.1": "Data",
            "1.1.2": "Exercises",
        }

        items = generator.article_items(toc)

        self.assertEqual([item.article_id for item in items], ["1.1.0", "1.1.1"])
        self.assertEqual(items[0].chapter_title, "Introduction")
        self.assertEqual(items[0].section_title, "A Motivating Example")

    def test_generate_questions_balances_types_and_marks_negative(self) -> None:
        toc = {"1": "Intro", "2": "Models"}
        for chapter in ["1", "2"]:
            for section in range(1, 7):
                toc[f"{chapter}.{section}"] = f"Section {chapter}.{section}"
                for article in range(1, 4):
                    toc[f"{chapter}.{section}.{article}"] = (
                        f"Topic {chapter}.{section}.{article}"
                    )

        items = generator.article_items(toc)
        questions = generator.generate_questions(items, target_count=16)

        self.assertEqual(len(questions), 16)
        self.assertEqual(
            {item["question_type"] for item in questions},
            {
                "definition",
                "explanation",
                "procedure",
                "application",
                "formula_concept",
                "comparison",
                "multi_hop",
                "negative",
            },
        )
        self.assertTrue(
            all(
                item["question_type"] == "negative"
                for item in questions
                if not item["relevant_article_ids"]
            )
        )


if __name__ == "__main__":
    unittest.main()
