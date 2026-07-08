"""Mocked Vertex AI TextEmbeddingModel with SDK-faithful interface."""

from dataclasses import dataclass, field
from typing import List

import numpy as np
from src.embeddings.local import LocalEmbeddingService


@dataclass
class MockEmbeddingValue:
    """Mirrors vertexai.language_models.TextEmbedding response object."""
    values: List[float] = field(default_factory=list)


class MockTextEmbeddingModel:
    """SDK-faithful mock of vertexai.language_models.TextEmbeddingModel.

    Usage mirrors production Vertex AI SDK:
        model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        embeddings = model.get_embeddings(["hello world"])
        vector = embeddings[0].values
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._local = LocalEmbeddingService()

    @classmethod
    def from_pretrained(cls, model_name: str) -> "MockTextEmbeddingModel":
        return cls(model_name=model_name)

    def get_embeddings(self, texts: List[str]) -> List[MockEmbeddingValue]:
        vectors = self._local.embed_batch(texts)
        return [MockEmbeddingValue(values=v) for v in vectors]
