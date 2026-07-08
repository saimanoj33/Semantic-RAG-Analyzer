"""Minimal FastAPI wrapper — signals deployability and Cloud Run readiness.

Note: FastAPI requires the 'fastapi' and 'uvicorn' packages.
This module is optional — core retrieval works without it.
Run with: uvicorn src.api.app:app --reload
"""

# Guard import — FastAPI is optional
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False

from typing import List, Optional


if _HAS_FASTAPI:

    app = FastAPI(
        title="Semantic RAG Engine",
        description="Context-Aware Retrieval Engine with dual strategy support",
        version="1.0.0",
    )

    class RetrieveRequest(BaseModel):
        query: str
        strategy: str = "raw"  # "raw" or "enhanced"
        top_k: int = 3
        include_trace: bool = False  # traces NOT returned by default

    class ChunkResult(BaseModel):
        chunk_id: str
        text: str
        score: float

    class RetrieveResponse(BaseModel):
        results: List[ChunkResult]
        top_score: float
        confidence: float
        abstained: bool
        reason: Optional[str] = None
        trace: Optional[dict] = None

    # Global state — initialized by startup
    _raw_retriever = None
    _enhanced_retriever = None

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/retrieve", response_model=RetrieveResponse)
    async def retrieve(req: RetrieveRequest):
        if _raw_retriever is None:
            raise HTTPException(503, "Service not initialized")
        retriever = _enhanced_retriever if req.strategy == "enhanced" else _raw_retriever
        if retriever is None:
            raise HTTPException(503, "Strategy not available")

        response, trace = retriever.retrieve(req.query)
        trace_dict = None
        if req.include_trace:
            from dataclasses import asdict
            trace_dict = {
                "query": trace.query,
                "strategy": trace.strategy,
                "expanded_queries": trace.expanded_queries,
                "latency_ms": trace.latency_ms,
                "embedding_latency_ms": trace.embedding_latency_ms,
                "search_latency_ms": trace.search_latency_ms,
                "fusion_latency_ms": trace.fusion_latency_ms,
                "abstained": trace.abstained,
            }

        return RetrieveResponse(
            results=[ChunkResult(chunk_id=r.chunk_id, text=r.text, score=r.score)
                     for r in response.results],
            top_score=response.top_score,
            confidence=response.confidence,
            abstained=response.abstained,
            reason=response.reason,
            trace=trace_dict,
        )

    def initialize(raw_retriever, enhanced_retriever):
        global _raw_retriever, _enhanced_retriever
        _raw_retriever = raw_retriever
        _enhanced_retriever = enhanced_retriever

else:
    # Stub when FastAPI not installed
    app = None

    def initialize(raw_retriever, enhanced_retriever):
        pass
