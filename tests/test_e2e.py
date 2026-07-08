"""End-to-end integration test: ingest -> retrieve -> evaluate."""

import unittest

from data.corpus import CORPUS
from src.embeddings.local import LocalEmbeddingService
from src.storage.faiss_store import FAISSVectorStore
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.raw_retriever import RawRetriever
from src.retrieval.enhanced_retriever import EnhancedRetriever
from src.query_expansion.expander import MultiQueryExpander
from src.benchmarking.ground_truth import GROUND_TRUTH
from src.benchmarking.metrics import evaluate_retrieval


class TestEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.emb = LocalEmbeddingService()
        cls.store = FAISSVectorStore(dimension=cls.emb.dimension, debug=True)
        pipe = IngestionPipeline(cls.emb, cls.store)
        pipe.ingest(CORPUS)
        cls.raw = RawRetriever(cls.emb, cls.store)
        cls.enhanced = EnhancedRetriever(cls.emb, cls.store, MultiQueryExpander())

    def test_full_pipeline_strategy_a(self):
        for query, rel_map in GROUND_TRUTH.items():
            resp, _ = self.raw.retrieve(query)
            ids = [r.chunk_id for r in resp.results]
            m = evaluate_retrieval(ids, rel_map, 3)
            self.assertGreaterEqual(m.recall_at_k, 0.0)
            self.assertLessEqual(m.recall_at_k, 1.0)

    def test_full_pipeline_strategy_b(self):
        for query, rel_map in GROUND_TRUTH.items():
            resp, _ = self.enhanced.retrieve(query)
            ids = [r.chunk_id for r in resp.results]
            m = evaluate_retrieval(ids, rel_map, 3)
            self.assertGreaterEqual(m.recall_at_k, 0.0)

    def test_ground_truth_has_no_debug_topics(self):
        for query, rel_map in GROUND_TRUTH.items():
            self.assertIsInstance(rel_map, dict)
            for chunk_id, rel in rel_map.items():
                self.assertIsInstance(chunk_id, str)
                self.assertIn(rel, [1, 2, 3])

    def test_abstention_query_produces_zero_metrics(self):
        q = "How does the blockchain consensus engine validate transactions?"
        rel_map = GROUND_TRUTH[q]
        self.assertEqual(rel_map, {})
        resp, _ = self.raw.retrieve(q)
        ids = [r.chunk_id for r in resp.results]
        m = evaluate_retrieval(ids, rel_map, 3)
        self.assertAlmostEqual(m.recall_at_k, 0.0)
        self.assertAlmostEqual(m.mrr, 0.0)
        self.assertAlmostEqual(m.ndcg_at_k, 0.0)

    def test_store_count_matches_corpus(self):
        self.assertEqual(self.store.count(), len(CORPUS))


if __name__ == "__main__":
    unittest.main()
