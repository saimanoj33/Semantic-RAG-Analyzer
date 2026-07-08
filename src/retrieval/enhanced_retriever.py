"""Strategy B: Multi-query expansion with weighted RRF fusion.

Key design decisions:
- Thresholding uses max_similarity (semantic), NOT rrf_score (rank-based)
- RRF drives ordering, semantic similarity drives filtering + abstention
- Per-variant dedup before fusion prevents score inflation
- Variant weights downweight later expansions (often lower quality)
"""

import logging
import time
from collections import defaultdict
from typing import Dict, List, Tuple

from src.config import MIN_SIMILARITY_SCORE, RRF_K, TOP_K, VARIANT_WEIGHTS
from src.embeddings.base import EmbeddingService
from src.query_expansion.expander import MultiQueryExpander
from src.retrieval.base import (
    FusionResult, RetrievalResponse, RetrievalTrace,
)
from src.storage.base import RetrievedChunk
from src.storage.faiss_store import FAISSVectorStore

logger = logging.getLogger(__name__)


def _dedup_ranked_list(ranked_list: List[str]) -> List[str]:
    """Remove duplicates preserving first-occurrence rank."""
    seen = set()
    cleaned = []
    for cid in ranked_list:
        if cid not in seen:
            seen.add(cid)
            cleaned.append(cid)
    return cleaned


def rrf_fuse(
    ranked_lists: List[List[str]],
    similarity_maps: List[Dict[str, float]],
    query_variants: List[str],
    weights: List[float] = VARIANT_WEIGHTS,
    rrf_k: int = RRF_K,
) -> List[FusionResult]:
    """Reciprocal Rank Fusion with per-variant weighting and dedup."""
    rrf_scores: Dict[str, float] = defaultdict(float)
    max_sims: Dict[str, float] = defaultdict(float)
    matched: Dict[str, List[str]] = defaultdict(list)

    for v_idx, ranked_list in enumerate(ranked_lists):
        weight = weights[v_idx] if v_idx < len(weights) else weights[-1]
        deduped = _dedup_ranked_list(ranked_list)
        variant = query_variants[v_idx] if v_idx < len(query_variants) else f"v{v_idx}"

        for rank, cid in enumerate(deduped, start=1):
            rrf_scores[cid] += weight * (1.0 / (rrf_k + rank))
            sim = similarity_maps[v_idx].get(cid, 0.0)
            max_sims[cid] = max(max_sims[cid], sim)
            matched[cid].append(variant)

    results = [
        FusionResult(
            chunk_id=c, rrf_score=rrf_scores[c],
            max_similarity=max_sims[c], matched_queries=matched[c],
        )
        for c in rrf_scores
    ]
    results.sort(key=lambda x: x.rrf_score, reverse=True)
    return results


class EnhancedRetriever:
    """Strategy B: Multi-query expansion + weighted RRF fusion."""

    def __init__(
        self, embedding_service: EmbeddingService,
        vector_store: FAISSVectorStore, expander: MultiQueryExpander,
        top_k: int = TOP_K, min_score: float = MIN_SIMILARITY_SCORE,
        search_k_per_variant: int = 10,
    ) -> None:
        self._emb = embedding_service
        self._store = vector_store
        self._expander = expander
        self._top_k = top_k
        self._min_score = min_score
        self._search_k = search_k_per_variant

    def retrieve(self, query: str) -> Tuple[RetrievalResponse, RetrievalTrace]:
        t_start = time.perf_counter()
        variants = self._expander.expand(query)

        # Embed variants
        t_embed = time.perf_counter()
        vecs = [self._emb.embed_text(v) for v in variants]
        emb_lat = (time.perf_counter() - t_embed) * 1000

        # Search per variant
        t_search = time.perf_counter()
        ranked_lists, sim_maps, all_scores = [], [], []
        for vec in vecs:
            res = self._store.search(vec, self._search_k)
            ranked_lists.append([r.chunk_id for r in res])
            sim_maps.append({r.chunk_id: r.score for r in res})
            all_scores.extend(r.score for r in res)
        search_lat = (time.perf_counter() - t_search) * 1000

        # RRF fusion
        t_fuse = time.perf_counter()
        fused = rrf_fuse(ranked_lists, sim_maps, variants)
        fuse_lat = (time.perf_counter() - t_fuse) * 1000

        # Threshold using max_similarity (semantic), NOT rrf_score
        top = fused[:self._top_k]
        ms = [f.max_similarity for f in top]
        max_s = max(ms) if ms else 0.0
        mean_s = sum(ms) / len(ms) if ms else 0.0

        kept = [f for f in top if f.max_similarity >= self._min_score]
        filt_count = len(top) - len(kept)

        # Dual-condition abstention
        abstained = max_s < self._min_score and mean_s < self._min_score * 0.75
        if abstained:
            kept = []

        # Build RetrievedChunk results
        lookup = {cid: (self._store._texts[i], self._store._metadata[i])
                  for i, cid in enumerate(self._store._ids)}

        chunks = []
        for f in kept:
            if f.chunk_id in lookup:
                txt, meta = lookup[f.chunk_id]
                chunks.append(RetrievedChunk(
                    chunk_id=f.chunk_id, text=txt,
                    score=f.max_similarity, metadata=meta))

        total_lat = (time.perf_counter() - t_start) * 1000
        conf = sum(c.score for c in chunks) / len(chunks) if chunks else 0.0

        resp = RetrievalResponse(
            results=chunks, top_score=max_s, confidence=conf,
            abstained=abstained,
            reason="no_semantic_match" if abstained else None)

        trace = RetrievalTrace(
            query=query, expanded_queries=variants,
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
            similarity_scores=[c.score for c in chunks],
            similarity_distribution=all_scores,
            rrf_scores=[f.rrf_score for f in kept],
            latency_ms=total_lat, embedding_latency_ms=emb_lat,
            search_latency_ms=search_lat, fusion_latency_ms=fuse_lat,
            strategy="enhanced", abstained=abstained,
            threshold=self._min_score, applied_filter_count=filt_count)

        return resp, trace
