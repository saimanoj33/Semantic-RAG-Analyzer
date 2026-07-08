"""Centralized configuration constants."""

# Embedding model — dimension is dynamically resolved from the model
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
EMBEDDING_VERSION: str = "v1.0"

# FAISS search parameters
TOP_K: int = 3
MIN_SIMILARITY_SCORE: float = 0.40

# RRF fusion parameters
# RRF_K=60: standard TREC-style constant preventing excessive
# rank dominance from top-1 positions in reciprocal rank fusion.
RRF_K: int = 60
VARIANT_WEIGHTS: list = [1.0, 0.9, 0.8]

# Chunking parameters
MAX_CHUNK_CHARS: int = 2048

# Reproducibility
RANDOM_SEED: int = 42
