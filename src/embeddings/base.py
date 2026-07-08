"""Abstract embedding service protocol."""

from typing import List, Protocol


class EmbeddingService(Protocol):
    """Protocol for embedding services.

    Implementations MUST return raw (unnormalized) vectors.
    Normalization is the VectorStore's responsibility.
    """

    def embed_text(self, text: str) -> List[float]:
        """Embed a single text into a vector. Returns raw vector of dim d."""
        ...

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts. Returns list of raw vectors."""
        ...

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        ...
