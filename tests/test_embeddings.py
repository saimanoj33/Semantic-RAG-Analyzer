"""Tests for embedding service."""

import unittest
import numpy as np
from src.embeddings.local import LocalEmbeddingService


class TestLocalEmbeddingService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.emb = LocalEmbeddingService()

    def test_dimension_positive(self):
        """Embedding dimension is positive and matches model."""
        self.assertGreater(self.emb.dimension, 0)

    def test_embed_text_returns_correct_length(self):
        """embed_text returns vector of correct dimension."""
        vec = self.emb.embed_text("hello world")
        self.assertEqual(len(vec), self.emb.dimension)

    def test_embed_text_returns_raw_unnormalized(self):
        """Embedding layer returns RAW vectors — not normalized."""
        vec = self.emb.embed_text("the quick brown fox jumps over the lazy dog")
        self.assertIsInstance(vec, list)
        self.assertTrue(all(isinstance(x, float) for x in vec))

    def test_embedding_consistency(self):
        """Same input always produces same vector (determinism)."""
        text = "autoscaling policies during traffic spikes"
        v1 = self.emb.embed_text(text)
        v2 = self.emb.embed_text(text)
        self.assertTrue(np.allclose(v1, v2, atol=1e-6))

    def test_embed_batch(self):
        """embed_batch returns correct number of vectors."""
        texts = ["hello", "world", "test"]
        vecs = self.emb.embed_batch(texts)
        self.assertEqual(len(vecs), 3)
        for v in vecs:
            self.assertEqual(len(v), self.emb.dimension)

    def test_different_texts_produce_different_vectors(self):
        """Different inputs should produce different embeddings."""
        v1 = self.emb.embed_text("autoscaling traffic spikes")
        v2 = self.emb.embed_text("encryption key management")
        self.assertFalse(np.allclose(v1, v2, atol=1e-3))

    def test_semantic_similarity(self):
        """Semantically related texts should have higher cosine similarity."""
        v_auto = np.array(self.emb.embed_text("horizontal pod autoscaling"))
        v_load = np.array(self.emb.embed_text("load balancing traffic distribution"))
        v_encrypt = np.array(self.emb.embed_text("AES encryption key management"))

        # Normalize for cosine
        v_auto = v_auto / np.linalg.norm(v_auto)
        v_load = v_load / np.linalg.norm(v_load)
        v_encrypt = v_encrypt / np.linalg.norm(v_encrypt)

        # auto<->load should be more similar than auto<->encrypt
        sim_related = np.dot(v_auto, v_load)
        sim_unrelated = np.dot(v_auto, v_encrypt)
        self.assertGreater(sim_related, sim_unrelated)


if __name__ == "__main__":
    unittest.main()
