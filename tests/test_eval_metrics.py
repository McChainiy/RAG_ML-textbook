from __future__ import annotations

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "run_retrieval_eval.py"
SPEC = importlib.util.spec_from_file_location("run_retrieval_eval", SCRIPT)
assert SPEC is not None
metrics = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = metrics
SPEC.loader.exec_module(metrics)


class EvalMetricsTests(unittest.TestCase):
    def test_cached_embedder_returns_saved_vector(self) -> None:
        embedder = metrics.CachedEmbedder(
            [{"question": "What is dropout?", "embedding": [0.1, 0.2]}]
        )

        self.assertEqual(embedder.embed("What is dropout?"), [0.1, 0.2])

    def test_unique_articles_preserves_first_rank(self) -> None:
        self.assertEqual(
            metrics.unique_articles(["a", "a", None, "b", "a"]),
            ["a", "b"],
        )

    def test_score_query(self) -> None:
        row = metrics.score_query(
            expected={"a", "b"},
            ranked=["x", "a", "b", "z"],
            top_k=4,
        )

        self.assertEqual(row["hit"], 1.0)
        self.assertEqual(row["recall"], 1.0)
        self.assertEqual(row["precision"], 0.5)
        self.assertEqual(row["mrr"], 0.5)
        self.assertAlmostEqual(row["ap"], ((1 / 2) + (2 / 3)) / 2)
        self.assertGreater(row["ndcg"], 0.0)

    def test_no_relevant_result(self) -> None:
        row = metrics.score_query(
            expected={"a"},
            ranked=["x", "y"],
            top_k=2,
        )

        self.assertEqual(row["hit"], 0.0)
        self.assertEqual(row["recall"], 0.0)
        self.assertEqual(row["mrr"], 0.0)
        self.assertEqual(row["ap"], 0.0)

    def test_report_prints_skipped_unanswerable_count(self) -> None:
        output = io.StringIO()
        rows = [
            {
                "hit": 1.0,
                "recall": 1.0,
                "precision": 0.5,
                "mrr": 1.0,
                "ap": 1.0,
                "ndcg": 1.0,
            }
        ]

        with redirect_stdout(output):
            metrics.print_report(rows, top_k=2, skipped=3)

        self.assertIn("Skipped unanswerable queries: 3", output.getvalue())


if __name__ == "__main__":
    unittest.main()
