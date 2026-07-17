from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "select_eval_splits.py"
SPEC = importlib.util.spec_from_file_location("select_eval_splits", SCRIPT)
assert SPEC is not None
selector = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = selector
SPEC.loader.exec_module(selector)


class SelectEvalSplitsTests(unittest.TestCase):
    def test_selects_balanced_disjoint_splits(self) -> None:
        rows = []
        for question_type in ["definition", "negative"]:
            for index in range(10):
                rows.append(
                    {
                        "id": f"{question_type}_{index}",
                        "question": f"{question_type} question {index}",
                        "question_type": question_type,
                        "difficulty": "medium",
                        "scope": "out_of_scope"
                        if question_type == "negative"
                        else "single_article",
                        "answerable": question_type != "negative",
                        "relevant_article_ids": []
                        if question_type == "negative"
                        else [str(index)],
                    }
                )

        dev, test = selector.select_splits(rows, dev_per_type=3, test_per_type=2)

        self.assertEqual(len(dev), 6)
        self.assertEqual(len(test), 4)
        self.assertEqual({row["split"] for row in dev}, {"dev"})
        self.assertEqual({row["split"] for row in test}, {"test"})
        self.assertEqual({row["review_status"] for row in dev}, {"synthetic_selected"})
        self.assertFalse({row["id"] for row in dev} & {row["id"] for row in test})
        self.assertEqual(
            sum(not row["answerable"] for row in dev),
            3,
        )
        self.assertEqual(
            sum(not row["answerable"] for row in test),
            2,
        )


if __name__ == "__main__":
    unittest.main()
