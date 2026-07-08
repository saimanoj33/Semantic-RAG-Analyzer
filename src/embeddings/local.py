"""Local embedding service using sentence-transformers.

Returns RAW (unnormalized) vectors.
Normalization is strictly owned by the VectorStore layer.

This simulates Vertex AI textembedding-gecko behavior
using dense semantic embeddings.
"""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


class LocalEmbeddingService:
    """Dense semantic embedding service using sentence-transformers.

    Uses singleton model caching to avoid repeated loading.
    Returns raw vectors — normalization is the VectorStore's responsibility.
    """

    _shared_model = None

    def __init__(self) -> None:
        if LocalEmbeddingService._shared_model is None:
            LocalEmbeddingService._shared_model = SentenceTransformer(EMBEDDING_MODEL)
        self._model = LocalEmbeddingService._shared_model

    def embed_text(self, text: str) -> List[float]:
        """Embed single text into raw dense vector."""
        vector = self._model.encode(
            text,
            normalize_embeddings=False,
            convert_to_numpy=True,
        )
        return vector.astype(np.float32).tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed batch of texts into raw dense vectors."""
        vectors = self._model.encode(
            texts,
            normalize_embeddings=False,
            convert_to_numpy=True,
            batch_size=32,
        )
        return vectors.astype(np.float32).tolist()

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()
