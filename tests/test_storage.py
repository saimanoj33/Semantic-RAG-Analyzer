"""Tests for FAISS vector store."""

import os
import shutil
import unittest

import numpy as np
import faiss

from src.storage.faiss_store import FAISSVectorStore
from src.storage.base import ChunkMetadata


def _make_meta(chunk_id):
    return ChunkMetadata(chunk_id=chunk_id, paragraph_index=0,
                         content_hash="test", embedding_version="v1")


class TestFAISSVectorStore(unittest.TestCase):

    def test_add_and_count(self):
        store = FAISSVectorStore(dimension=3, debug=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1, 0, 0], [0, 1, 0]],
            metadata=[_make_meta("a"), _make_meta("b")],
            texts=["text a", "text b"],
        )
        self.assertEqual(store.count(), 2)

    def test_search_ordering(self):
        """Results ordered by descending cosine similarity."""
        store = FAISSVectorStore(dimension=3)
        store.add(
            ids=["x", "y", "z"],
            vectors=[[1, 0, 0], [0.9, 0.1, 0], [0, 0, 1]],
            metadata=[_make_meta(c) for c in ["x", "y", "z"]],
            texts=["x", "y", "z"],
        )
        results = store.search([1, 0, 0], 3)
        self.assertEqual(results[0].chunk_id, "x")
        self.assertGreater(results[0].score, results[1].score)
        self.assertGreater(results[1].score, results[2].score)

    def test_cosine_score_range(self):
        """Cosine similarity scores should be in [-1, 1]."""
        store = FAISSVectorStore(dimension=3)
        store.add(
            ids=["a"], vectors=[[1, 2, 3]],
            metadata=[_make_meta("a")], texts=["a"],
        )
        results = store.search([4, 5, 6], 1)
        for r in results:
            self.assertGreaterEqual(r.score, -1.0 - 1e-6)
            self.assertLessEqual(r.score, 1.0 + 1e-6)

    def test_prepare_query_normalizes(self):
        """_prepare_query produces unit vector."""
        store = FAISSVectorStore(dimension=3)
        prepared = store._prepare_query([3, 4, 0])
        norm = np.linalg.norm(prepared)
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_assert_normalized_debug_mode(self):
        """_assert_normalized only runs in debug mode."""
        store_debug = FAISSVectorStore(dimension=3, debug=True)
        store_release = FAISSVectorStore(dimension=3, debug=False)
        store_debug.add(["a"], [[1, 0, 0]], [_make_meta("a")], ["a"])
        store_release.add(["a"], [[1, 0, 0]], [_make_meta("a")], ["a"])

    def test_length_mismatch_raises(self):
        store = FAISSVectorStore(dimension=3)
        with self.assertRaises(ValueError):
            store.add(["a", "b"], [[1, 0, 0]], [_make_meta("a")], ["a"])

    def test_search_empty_store(self):
        store = FAISSVectorStore(dimension=3)
        results = store.search([1, 0, 0], 3)
        self.assertEqual(results, [])

    def test_persistence_roundtrip(self):
        """Save and load produces identical results."""
        store = FAISSVectorStore(dimension=3)
        store.add(
            ids=["a", "b"],
            vectors=[[1, 0, 0], [0, 1, 0]],
            metadata=[_make_meta("a"), _make_meta("b")],
            texts=["text a", "text b"],
        )

        tmpdir = os.path.join(os.path.dirname(__file__), "..", "_test_artifacts")
        try:
            store.save(tmpdir)
            loaded = FAISSVectorStore.load(tmpdir)
            self.assertEqual(loaded.count(), 2)
            results = loaded.search([1, 0, 0], 2)
            self.assertEqual(results[0].chunk_id, "a")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_normalization_preserves_direction(self):
        """Normalization should preserve vector direction."""
        store = FAISSVectorStore(dimension=3)
        vec = [3.0, 4.0, 0.0]
        prepared = store._prepare_query(vec)
        # Direction should be same: [0.6, 0.8, 0.0]
        self.assertAlmostEqual(float(prepared[0, 0]), 0.6, places=4)
        self.assertAlmostEqual(float(prepared[0, 1]), 0.8, places=4)


if __name__ == "__main__":
    unittest.main()
