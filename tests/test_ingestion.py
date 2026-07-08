"""Tests for ingestion pipeline."""

import unittest
from src.embeddings.local import LocalEmbeddingService
from src.storage.faiss_store import FAISSVectorStore
from src.ingestion.pipeline import IngestionPipeline, _content_hash, _split_oversized


class TestIngestion(unittest.TestCase):

    def test_deterministic_ordering(self):
        """Chunks are sorted by chunk_id for deterministic index ordering."""
        corpus = [
            {"chunk_id": "chunk_z", "text": "z text about something"},
            {"chunk_id": "chunk_a", "text": "a text about another thing"},
            {"chunk_id": "chunk_m", "text": "m text about middle topics"},
        ]
        emb = LocalEmbeddingService()
        store = FAISSVectorStore(dimension=emb.dimension)
        pipe = IngestionPipeline(emb, store)
        pipe.ingest(corpus)
        self.assertEqual(store._ids, ["chunk_a", "chunk_m", "chunk_z"])

    def test_content_hash_deterministic(self):
        h1 = _content_hash("hello world")
        h2 = _content_hash("hello world")
        self.assertEqual(h1, h2)

    def test_content_hash_different(self):
        h1 = _content_hash("hello")
        h2 = _content_hash("world")
        self.assertNotEqual(h1, h2)

    def test_ingestion_stats(self):
        corpus = [
            {"chunk_id": "a", "text": "short text here"},
            {"chunk_id": "b", "text": "a somewhat longer text here for testing purposes"},
        ]
        emb = LocalEmbeddingService()
        store = FAISSVectorStore(dimension=emb.dimension)
        pipe = IngestionPipeline(emb, store)
        stats = pipe.ingest(corpus)
        self.assertEqual(stats.total_chunks, 2)
        self.assertGreater(stats.avg_chunk_chars, 0)

    def test_no_topic_in_metadata(self):
        """ChunkMetadata has NO topic field."""
        corpus = [{"chunk_id": "test", "text": "test text about something"}]
        emb = LocalEmbeddingService()
        store = FAISSVectorStore(dimension=emb.dimension)
        pipe = IngestionPipeline(emb, store)
        pipe.ingest(corpus)
        meta = store._metadata[0]
        self.assertFalse(hasattr(meta, 'topic'))

    def test_split_oversized(self):
        short = "This is short."
        self.assertEqual(_split_oversized(short, 100), [short])
        long = "First sentence. Second sentence. Third sentence."
        chunks = _split_oversized(long, 30)
        self.assertGreater(len(chunks), 1)


if __name__ == "__main__":
    unittest.main()
