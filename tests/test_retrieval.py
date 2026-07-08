"""Tests for retrieval strategies."""

import unittest
import numpy as np
from src.embeddings.local import LocalEmbeddingService
from src.storage.faiss_store import FAISSVectorStore
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.raw_retriever import RawRetriever
from src.retrieval.enhanced_retriever import EnhancedRetriever, rrf_fuse, _dedup_ranked_list
from src.query_expansion.expander import MultiQueryExpander
from data.corpus import CORPUS


def _setup_system():
    emb = LocalEmbeddingService()
    store = FAISSVectorStore(dimension=emb.dimension, debug=True)
    pipe = IngestionPipeline(emb, store)
    pipe.ingest(CORPUS)
    return emb, store


class TestRawRetriever(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.emb, cls.store = _setup_system()
        cls.retriever = RawRetriever(cls.emb, cls.store)

    def test_returns_results_or_abstains(self):
        """Retrieval returns results above threshold OR correctly abstains."""
        resp, trace = self.retriever.retrieve("How does the system handle peak load?")
        # Either results exist, or the system properly abstained
        if resp.abstained:
            self.assertEqual(len(resp.results), 0)
            self.assertEqual(resp.reason, "no_semantic_match")
        else:
            self.assertGreater(len(resp.results), 0)
        self.assertEqual(trace.strategy, "raw")

    def test_deterministic(self):
        q = "How does the system handle peak load?"
        r1, _ = self.retriever.retrieve(q)
        r2, _ = self.retriever.retrieve(q)
        self.assertEqual([r.chunk_id for r in r1.results],
                         [r.chunk_id for r in r2.results])

    def test_trace_has_distribution(self):
        """Trace always captures pre-threshold score distribution."""
        _, trace = self.retriever.retrieve("How does the system handle peak load?")
        self.assertGreater(len(trace.similarity_distribution), 0)
        self.assertEqual(trace.expanded_queries, [])

    def test_trace_latency_fields(self):
        _, trace = self.retriever.retrieve("How does the system handle peak load?")
        self.assertGreater(trace.latency_ms, 0)
        self.assertGreater(trace.embedding_latency_ms, 0)
        self.assertGreater(trace.search_latency_ms, 0)
        self.assertEqual(trace.fusion_latency_ms, 0.0)

    def test_abstention_high_threshold(self):
        """With very high threshold, system should abstain."""
        retriever = RawRetriever(self.emb, self.store, min_score=0.99)
        resp, trace = retriever.retrieve("How does the system handle peak load?")
        self.assertTrue(resp.abstained)
        self.assertEqual(resp.results, [])
        self.assertEqual(resp.reason, "no_semantic_match")

    def test_monotonic_ranking(self):
        """Higher similarity scores correspond to earlier ranks."""
        resp, _ = self.retriever.retrieve("How does the system handle peak load?")
        if len(resp.results) >= 2:
            scores = [r.score for r in resp.results]
            for i in range(len(scores) - 1):
                self.assertGreaterEqual(scores[i], scores[i+1])

    def test_scores_in_valid_range(self):
        """All returned scores should be within cosine range."""
        _, trace = self.retriever.retrieve("How does the system handle peak load?")
        for s in trace.similarity_distribution:
            self.assertGreaterEqual(s, -1.0 - 1e-6)
            self.assertLessEqual(s, 1.0 + 1e-6)


class TestDedup(unittest.TestCase):

    def test_dedup_preserves_order(self):
        self.assertEqual(_dedup_ranked_list(["a", "b", "a", "c"]), ["a", "b", "c"])

    def test_dedup_empty(self):
        self.assertEqual(_dedup_ranked_list([]), [])


class TestRRFFusion(unittest.TestCase):

    def test_basic_fusion(self):
        lists = [["a", "b", "c"], ["b", "a", "d"]]
        sim_maps = [{"a": 0.9, "b": 0.8, "c": 0.7}, {"b": 0.85, "a": 0.75, "d": 0.6}]
        results = rrf_fuse(lists, sim_maps, ["v1", "v2"])
        ids = [r.chunk_id for r in results]
        self.assertIn("a", ids[:2])
        self.assertIn("b", ids[:2])

    def test_matched_queries_tracking(self):
        lists = [["a", "b"], ["b", "c"]]
        sim_maps = [{"a": 0.9, "b": 0.8}, {"b": 0.85, "c": 0.7}]
        results = rrf_fuse(lists, sim_maps, ["q1", "q2"])
        b_result = [r for r in results if r.chunk_id == "b"][0]
        self.assertIn("q1", b_result.matched_queries)
        self.assertIn("q2", b_result.matched_queries)

    def test_dedup_before_fusion(self):
        """Duplicates within same variant don't inflate scores."""
        lists_dup = [["a", "a", "a"]]
        lists_clean = [["a"]]
        sim = [{"a": 0.9}]
        r_dup = rrf_fuse(lists_dup, sim, ["v1"])
        r_clean = rrf_fuse(lists_clean, sim, ["v1"])
        self.assertAlmostEqual(r_dup[0].rrf_score, r_clean[0].rrf_score)


class TestEnhancedRetriever(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.emb, cls.store = _setup_system()
        cls.retriever = EnhancedRetriever(cls.emb, cls.store, MultiQueryExpander())

    def test_returns_results(self):
        resp, trace = self.retriever.retrieve("How does the system handle peak load?")
        self.assertEqual(trace.strategy, "enhanced")
        self.assertGreater(len(trace.expanded_queries), 0)

    def test_trace_has_rrf_scores(self):
        resp, trace = self.retriever.retrieve("How does the system handle peak load?")
        if not resp.abstained:
            self.assertGreater(len(trace.rrf_scores), 0)


if __name__ == "__main__":
    unittest.main()
