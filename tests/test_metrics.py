"""Tests for IR metrics."""

import math
import unittest

from src.benchmarking.metrics import (
    recall_at_k, precision_at_k, reciprocal_rank,
    ndcg_at_k, hit_rate_at_k, abstention_rate,
    classify_failure, evaluate_retrieval, FailureCategory,
)


class TestRecallAtK(unittest.TestCase):

    def test_perfect_recall(self):
        self.assertAlmostEqual(recall_at_k(["a", "b", "c"], ["a", "b", "c"], 3), 1.0)

    def test_zero_recall(self):
        self.assertAlmostEqual(recall_at_k(["x", "y", "z"], ["a", "b"], 3), 0.0)

    def test_partial_recall(self):
        self.assertAlmostEqual(recall_at_k(["a", "x", "y"], ["a", "b"], 3), 0.5)

    def test_empty_relevant(self):
        self.assertAlmostEqual(recall_at_k(["a", "b"], [], 2), 0.0)


class TestPrecisionAtK(unittest.TestCase):

    def test_perfect_precision(self):
        self.assertAlmostEqual(precision_at_k(["a", "b"], ["a", "b"], 2), 1.0)

    def test_zero_precision(self):
        self.assertAlmostEqual(precision_at_k(["x", "y"], ["a", "b"], 2), 0.0)

    def test_k_zero(self):
        self.assertAlmostEqual(precision_at_k([], ["a"], 0), 0.0)


class TestMRR(unittest.TestCase):

    def test_first_position(self):
        self.assertAlmostEqual(reciprocal_rank(["a", "b", "c"], ["a"]), 1.0)

    def test_second_position(self):
        self.assertAlmostEqual(reciprocal_rank(["x", "a", "c"], ["a"]), 0.5)

    def test_third_position(self):
        self.assertAlmostEqual(reciprocal_rank(["x", "y", "a"], ["a"]), 1/3, places=5)

    def test_not_found_returns_zero(self):
        """MRR returns 0.0 when no relevant chunk in results."""
        self.assertAlmostEqual(reciprocal_rank(["x", "y", "z"], ["a"]), 0.0)

    def test_empty_relevant_returns_zero(self):
        """MRR returns 0.0 for abstention queries (no relevant exist)."""
        self.assertAlmostEqual(reciprocal_rank(["a", "b"], []), 0.0)

    def test_only_first_relevant_counts(self):
        """MRR = 1/rank of FIRST relevant. Second relevant doesn't matter."""
        mrr1 = reciprocal_rank(["x", "a", "b"], ["a", "b"])
        mrr2 = reciprocal_rank(["x", "a", "y"], ["a", "b"])
        # Both should return 0.5 (first relevant at position 2)
        self.assertAlmostEqual(mrr1, 0.5)
        self.assertAlmostEqual(mrr2, 0.5)


class TestNDCG(unittest.TestCase):

    def test_perfect_ndcg(self):
        """Perfect ranking: highest relevance first."""
        rel = {"a": 3, "b": 2, "c": 1}
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c"], rel, 3), 1.0)

    def test_zero_ndcg(self):
        """No relevant chunks retrieved."""
        rel = {"a": 3, "b": 2}
        self.assertAlmostEqual(ndcg_at_k(["x", "y"], rel, 2), 0.0)

    def test_graded_relevance_matters(self):
        """Wrong order gives NDCG < 1.0 with graded relevance."""
        rel = {"a": 3, "b": 2, "c": 1}
        ndcg_wrong = ndcg_at_k(["c", "b", "a"], rel, 3)  # worst first
        ndcg_right = ndcg_at_k(["a", "b", "c"], rel, 3)  # best first
        self.assertLess(ndcg_wrong, ndcg_right)
        self.assertAlmostEqual(ndcg_right, 1.0)

    def test_empty_relevance_map(self):
        """NDCG with empty relevance (abstention query)."""
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], {}, 2), 0.0)


class TestHitRate(unittest.TestCase):

    def test_hit(self):
        self.assertAlmostEqual(hit_rate_at_k(["x", "a"], ["a"], 2), 1.0)

    def test_miss(self):
        self.assertAlmostEqual(hit_rate_at_k(["x", "y"], ["a"], 2), 0.0)


class TestAbstentionRate(unittest.TestCase):

    def test_rate(self):
        self.assertAlmostEqual(abstention_rate([True, False, True]), 2/3, places=5)

    def test_empty(self):
        self.assertAlmostEqual(abstention_rate([]), 0.0)


class TestFailureClassification(unittest.TestCase):

    def test_semantic_miss(self):
        f = classify_failure(["x", "y"], ["a", "b"], 2)
        self.assertEqual(f, FailureCategory.SEMANTIC_MISS)

    def test_no_failure(self):
        f = classify_failure(["a", "b", "c"], ["a", "b", "c"], 3)
        self.assertIsNone(f)

    def test_abstention_query(self):
        f = classify_failure(["x", "y"], [], 2)
        self.assertIsNone(f)


class TestEvaluateRetrieval(unittest.TestCase):

    def test_full_evaluation(self):
        rel = {"a": 3, "b": 2, "c": 1}
        m = evaluate_retrieval(["a", "b", "c"], rel, 3)
        self.assertAlmostEqual(m.recall_at_k, 1.0)
        self.assertAlmostEqual(m.precision_at_k, 1.0)
        self.assertAlmostEqual(m.mrr, 1.0)
        self.assertAlmostEqual(m.ndcg_at_k, 1.0)
        self.assertAlmostEqual(m.hit_rate_at_k, 1.0)


if __name__ == "__main__":
    unittest.main()
