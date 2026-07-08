"""FAISS vector store with IndexFlatIP for cosine similarity.

Normalization ownership:
- This layer is the SINGLE SOURCE OF TRUTH for L2 normalization.
- Embedding layer returns raw vectors.
- _prepare_batch() normalizes for ingestion.
- _prepare_query() normalizes + reshapes for search.
- _assert_normalized() runs ONLY in debug mode (NOT hot path).
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
import pandas as pd

from src.storage.base import ChunkMetadata, RetrievedChunk

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """FAISS-backed vector store using IndexFlatIP (cosine via normalized IP).

    Args:
        dimension: Embedding vector dimension.
        debug: If True, run normalization assertions on add(). NOT for hot path.
    """

    def __init__(self, dimension: int, debug: bool = False) -> None:
        self._dimension = dimension
        self._debug = debug
        self._index = faiss.IndexFlatIP(dimension)
        # Parallel arrays — index order = metadata order
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._metadata: List[ChunkMetadata] = []

    def _prepare_batch(self, vectors: List[List[float]]) -> np.ndarray:
        """Prepare batch vectors for indexing with L2 normalization."""
        arr = np.array(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        faiss.normalize_L2(arr)
        return arr

    def _prepare_query(self, vector: List[float]) -> np.ndarray:
        """Prepare single query vector — handles shape + normalization.

        This reshape guard prevents silent normalization bugs.
        """
        arr = np.array(vector, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arr = arr.copy()  # faiss.normalize_L2 needs contiguous writable array
        faiss.normalize_L2(arr)
        return arr

    def _assert_normalized(self, vectors: np.ndarray) -> None:
        """Debug assertion — validates L2 normalization.

        O(n) operation. Runs ONLY when debug=True.
        """
        norms = np.linalg.norm(vectors, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-2), (
            f"Normalization failed: norms={norms}"
        )

    def add(
        self,
        ids: List[str],
        vectors: List[List[float]],
        metadata: List[ChunkMetadata],
        texts: List[str],
    ) -> None:
        """Add vectors with metadata to the FAISS index.

        Vectors are L2-normalized before indexing.
        """
        if len(ids) != len(vectors) or len(ids) != len(metadata) or len(ids) != len(texts):
            raise ValueError(
                f"Length mismatch: ids={len(ids)}, vectors={len(vectors)}, "
                f"metadata={len(metadata)}, texts={len(texts)}"
            )

        prepared = self._prepare_batch(vectors)

        if self._debug:
            self._assert_normalized(prepared)

        self._index.add(prepared)
        self._ids.extend(ids)
        self._texts.extend(texts)
        self._metadata.extend(metadata)

        logger.info("Added %d vectors to FAISS index. Total: %d", len(ids), self.count())

    def search(
        self,
        query_vector: List[float],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """Search for top-k most similar vectors using cosine similarity."""
        if self.count() == 0:
            return []

        effective_k = min(top_k, self.count())
        prepared = self._prepare_query(query_vector)
        scores, indices = self._index.search(prepared, effective_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=self._ids[idx],
                    text=self._texts[idx],
                    score=float(score),
                    metadata=self._metadata[idx],
                )
            )
        return results

    def count(self) -> int:
        return self._index.ntotal

    # --- Persistence ---

    def save(self, directory: str) -> None:
        """Save index, metadata, and manifest to disk."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        # 1. FAISS index
        faiss.write_index(self._index, str(path / "index.faiss"))

        # 2. Metadata as parquet
        records = []
        for i, meta in enumerate(self._metadata):
            records.append({
                "chunk_id": meta.chunk_id,
                "text": self._texts[i],
                "paragraph_index": meta.paragraph_index,
                "embedding_version": meta.embedding_version,
                "content_hash": meta.content_hash,
            })
        df = pd.DataFrame(records)
        df.to_parquet(path / "chunks.parquet", index=False)

        # 3. Manifest
        manifest = {
            "embedding_model_name": "all-MiniLM-L6-v2",
            "embedding_dimension": self._dimension,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunk_count": self.count(),
            "faiss_index_type": "IndexFlatIP",
        }
        with open(path / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

        logger.info("Saved FAISS store to %s (%d vectors)", path, self.count())

    @classmethod
    def load(cls, directory: str, debug: bool = False) -> "FAISSVectorStore":
        """Load index, metadata, and manifest from disk."""
        path = Path(directory)

        with open(path / "manifest.json") as f:
            manifest = json.load(f)

        dimension = manifest["embedding_dimension"]
        store = cls(dimension=dimension, debug=debug)
        store._index = faiss.read_index(str(path / "index.faiss"))

        df = pd.read_parquet(path / "chunks.parquet")
        store._ids = df["chunk_id"].tolist()
        store._texts = df["text"].tolist()
        store._metadata = [
            ChunkMetadata(
                chunk_id=row["chunk_id"],
                paragraph_index=row["paragraph_index"],
                content_hash=row["content_hash"],
                embedding_version=row["embedding_version"],
            )
            for _, row in df.iterrows()
        ]

        logger.info("Loaded FAISS store from %s (%d vectors)", path, store.count())
        return store
