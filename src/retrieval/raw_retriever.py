"""Strategy A: Raw cosine vector search (direct embedding similarity)."""

import logging
import time
from typing import List, Tuple

from src.config import MIN_SIMILARITY_SCORE, TOP_K
from src.embeddings.base import EmbeddingService
from src.retrieval.base import RetrievalResponse, RetrievalTrace
from src.storage.faiss_store import FAISSVectorStore

logger = logging.getLogger(__name__)


class RawRetriever:
    """Strategy A: Direct embedding search with cosine similarity.

    Flow: embed query -> FAISS search -> score threshold -> abstention check.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: FAISSVectorStore,
        top_k: int = TOP_K,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> None:
        self._emb = embedding_service
        self._store = vector_store
        self._top_k = top_k
        self._min_score = min_score

    def retrieve(self, query: str) -> Tuple[RetrievalResponse, RetrievalTrace]:
        """Execute raw cosine retrieval with full trace."""
        t_start = time.perf_counter()

        # 1. Embed query
        t_embed = time.perf_counter()
        query_vector = self._emb.embed_text(query)
        emb_lat = (time.perf_counter() - t_embed) * 1000

        # 2. Search
        t_search = time.perf_counter()
        raw_results = self._store.search(query_vector, self._top_k)
        search_lat = (time.perf_counter() - t_search) * 1000

        # 3. Capture ALL scores pre-threshold
        all_scores = [r.score for r in raw_results]

        # 4. Compute threshold stats
        max_score = max(all_scores) if all_scores else 0.0
        mean_score = sum(all_scores) / len(all_scores) if all_scores else 0.0

        # 5. Filter by threshold
        filtered = [r for r in raw_results if r.score >= self._min_score]
        filter_count = len(raw_results) - len(filtered)

        # 6. Dual-condition abstention
        abstained = (
            max_score < self._min_score
            and mean_score < self._min_score * 0.75
        )
        if abstained:
            filtered = []

        total_lat = (time.perf_counter() - t_start) * 1000

        # Build response
        conf = sum(r.score for r in filtered) / len(filtered) if filtered else 0.0
        response = RetrievalResponse(
            results=filtered,
            top_score=max_score,
            confidence=conf,
            abstained=abstained,
            reason="no_semantic_match" if abstained else None,
        )

        trace = RetrievalTrace(
            query=query,
            expanded_queries=[],
            retrieved_chunk_ids=[r.chunk_id for r in filtered],
            similarity_scores=[r.score for r in filtered],
            similarity_distribution=all_scores,
            rrf_scores=[],
            latency_ms=total_lat,
            embedding_latency_ms=emb_lat,
            search_latency_ms=search_lat,
            fusion_latency_ms=0.0,
            strategy="raw",
            abstained=abstained,
            threshold=self._min_score,
            applied_filter_count=filter_count,
        )

        return response, trace
