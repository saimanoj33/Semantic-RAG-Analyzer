"""Retrieval layer base types — shared across Strategy A and B."""

from dataclasses import dataclass, field
from typing import List, Literal, Optional

from src.storage.base import RetrievedChunk


@dataclass
class FusionResult:
    """Result from RRF fusion with dual scores + provenance."""
    chunk_id: str
    rrf_score: float           # ranking stability — used for ordering
    max_similarity: float      # semantic confidence — used for thresholding
    matched_queries: List[str] # which variants retrieved this chunk


@dataclass
class RetrievalResponse:
    """Complete retrieval response with abstention support."""
    results: List[RetrievedChunk]
    top_score: float
    confidence: float
    abstained: bool
    reason: Optional[str] = None


@dataclass
class RetrievalTrace:
    """Full observability trace for a retrieval call."""
    query: str = ""
    expanded_queries: List[str] = field(default_factory=list)
    retrieved_chunk_ids: List[str] = field(default_factory=list)
    similarity_scores: List[float] = field(default_factory=list)
    similarity_distribution: List[float] = field(default_factory=list)
    rrf_scores: List[float] = field(default_factory=list)
    latency_ms: float = 0.0
    embedding_latency_ms: float = 0.0
    search_latency_ms: float = 0.0
    fusion_latency_ms: float = 0.0
    strategy: str = "raw"  # Literal["raw", "enhanced"]
    abstained: bool = False
    threshold: float = 0.0
    applied_filter_count: int = 0
