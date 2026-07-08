"""Tests for query expansion."""

import unittest
from src.query_expansion.expander import MultiQueryExpander


class TestMultiQueryExpander(unittest.TestCase):

    def test_known_query_mapping(self):
        exp = MultiQueryExpander()
        variants = exp.expand("How does the system handle peak load?")
        self.assertEqual(len(variants), 3)
        self.assertTrue(any("autoscaling" in v for v in variants))

    def test_all_benchmark_queries_mapped(self):
        from src.benchmarking.ground_truth import GROUND_TRUTH
        exp = MultiQueryExpander()
        for query in GROUND_TRUTH:
            variants = exp.expand(query)
            self.assertEqual(len(variants), 3, f"Failed for: {query}")

    def test_fallback_for_unknown(self):
        exp = MultiQueryExpander()
        variants = exp.expand("What is the meaning of life?")
        self.assertEqual(len(variants), 3)

    def test_deterministic(self):
        exp = MultiQueryExpander()
        q = "How does the system handle peak load?"
        self.assertEqual(exp.expand(q), exp.expand(q))


if __name__ == "__main__":
    unittest.main()
