# Semantic RAG Engine

A context-aware retrieval engine with retrieval-engineering-focused RAG architecture and dual strategy benchmarking. The project intentionally avoids orchestration frameworks (LangChain, LlamaIndex) to expose retrieval mechanics, vector semantics, ranking behavior, and evaluation methodology directly.

This project intentionally prioritizes retrieval correctness, evaluation methodology, and deterministic benchmarking over full orchestration frameworks or end-to-end chat interfaces.

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────────┐
│  Corpus     │───►│  Ingestion   │───►│  FAISS Vector    │
│(eval corpus)│    │  Pipeline    │    │  Store           │
└─────────────┘    │ • chunk      │    │ • L2 normalize   │
                   │ • hash       │    │ • IndexFlatIP    │
                   │ • sort       │    │ • cosine search  │
                   │ • embed      │    └────────┬─────────┘
                   └──────────────┘             │
                                                ▼
┌────────────────────────────────────────────────────────┐
│              Retrieval Layer                           │
│  ┌──────────────────┐    ┌──────────────────────────┐  │
│  │ Strategy A (Raw) │    │ Strategy B (Enhanced)    │  │
│  │ embed → search   │    │ expand → embed variants  │  │
│  │ → threshold      │    │ → search per variant     │  │
│  │ → abstain        │    │ → dedup → RRF fusion     │  │
│  └──────────────────┘    │ → semantic threshold     │  │
│                          │ → abstain                │  │
│                          └──────────────────────────┘  │
└────────────────────────────┬───────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────┐
│              Evaluation Layer                           │
│  • Recall@K  • Precision@K  • MRR  • NDCG@K  • Hit@K    │
│  • Graded relevance (3/2/1)                             │
│  • Failure classification                               │
│  • Retrieval traces with latency decomposition          │
└─────────────────────────────────────────────────────────┘
```

## Repository Structure

```text
src/
├── api/               # FastAPI retrieval endpoint
├── benchmarking/      # IR metrics, benchmark runner, ground truth
├── embeddings/        # Embedding services and Vertex AI mocks
├── ingestion/         # Corpus ingestion and chunking pipeline
├── query_expansion/   # Deterministic semantic query expansion
├── retrieval/         # Raw and enhanced retrieval strategies
└── storage/           # FAISS vector store implementation

tests/                 # End-to-end and component test suite (70 tests)
data/                  # Evaluation corpus (15 chunks with semantic overlap)
debug_only/            # Isolated topic metadata (never imported in src/)
retrieval_benchmark.md # Benchmark evidence and comparison report
```

## Key Design Decisions

### Embedding Model
Uses `sentence-transformers/all-MiniLM-L6-v2` to simulate Vertex AI `textembedding-gecko` behavior with dense semantic embeddings. Model is loaded once via singleton caching to avoid repeated initialization overhead. Vertex AI SDK interfaces (`TextEmbeddingModel`, `GenerativeModel`) are locally mocked through adapter classes in `src/embeddings/vertex_mock.py` and `src/query_expansion/expander.py`.

### Normalization Ownership
L2 normalization is enforced **exclusively** in the `FAISSVectorStore` layer via `faiss.normalize_L2()`. The embedding service returns raw vectors. No other module normalizes. This prevents double-normalization bugs and ensures cosine similarity = inner product on unit vectors.

### Similarity Metric Choice

Cosine similarity was chosen over Euclidean distance because semantic embeddings primarily encode directional information rather than absolute vector magnitude. After L2 normalization, cosine similarity becomes equivalent to inner product search (`IndexFlatIP`), making it both computationally efficient and semantically meaningful.

Euclidean distance is less appropriate for dense semantic retrieval because differences in vector norm can dominate semantic directionality — two semantically similar embeddings may have different magnitudes, distorting Euclidean rankings. Cosine similarity is the standard metric for transformer-based retrieval systems and aligns with how production systems such as Vertex AI Matching Engine typically operate.

### Threshold Calibration
`MIN_SIMILARITY_SCORE = 0.40` is calibrated for MiniLM's dense embedding score distribution where semantic matches cluster at 0.38–0.52. This is model-specific — switching embedding models requires recalibration against observed score distributions. With TF-IDF/sparse embeddings, the correct threshold would be different (e.g., 0.15–0.35).

### Thresholding Strategy
- **Strategy A:** Cosine similarity threshold → dual-condition abstention
- **Strategy B:** RRF score drives **ordering**. Semantic similarity (`max_similarity`) drives **thresholding and abstention**. RRF is rank-based and unitless — never used for confidence decisions.

### RRF Fusion (k=60)
RRF was chosen because it is robust to score-scale mismatch across heterogeneous retrieval variants — each expansion query may produce scores in different ranges, and RRF normalizes this through rank-based aggregation. `RRF_K=60` is the standard TREC-style constant preventing excessive rank dominance from top-1 positions. Per-variant deduplication occurs **before** fusion to prevent score inflation.

### Ground Truth Isolation
`GROUND_TRUTH` contains **only** `{query: {chunk_id: relevance_grade}}`. Topic labels live in `debug_only/topic_map.json` and are **never imported** by any `src/` module. This prevents evaluation leakage.

### ANN Index Scaling

| Index | Complexity | Tradeoff |
|-------|-----------|----------|
| FlatIP | Exact O(N) | Best recall, deterministic — used here |
| IVF | Approximate | Scalable, needs training |
| HNSW | Graph ANN | Low latency, memory heavy |
| PQ | Compressed ANN | Cheaper memory, lower recall |

### Future: Cross-Encoder Reranking

Current retrieval uses bi-encoder embeddings only. Production systems commonly add a reranking stage using cross-encoder models (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`, Cohere Rerank, Vertex AI rerankers, `bge-reranker-large`). This improves precision through pairwise query-document scoring at the cost of higher latency (~50–200ms per query-document pair).

## Benchmark Results

```
Metric                 Strategy A   Strategy B      Delta
----------------------------------------------------------------------
recall@k                    0.444        0.722     +0.278
precision@k                 0.444        0.722     +0.278
mrr                         0.833        0.833     +0.000
ndcg@k                      0.581        0.747     +0.166
hit_rate@k                  0.833        0.833     +0.000
----------------------------------------------------------------------
Abstention Rate:     A=0.17  B=0.00
```

Strategy B improved retrieval coverage and ranking quality across the controlled benchmark set: Recall@3 +0.278 (+62.5%), NDCG@3 +0.166 (+28.6%), with abstention rate dropping from 0.17 to 0.00.

### Retrieval Trace Example

```json
{
  "query": "How are API requests authenticated and authorized?",
  "strategy": "enhanced",
  "expanded_queries": [
    "OAuth 2.0 PKCE JWT token validation centralized authorization",
    "role-based access control RBAC API gateway request signing",
    "endpoint encryption mutual TLS certificate rotation security"
  ],
  "results": [
    {"chunk_id": "chunk_access_control", "score": 0.49, "rrf_score": 0.032},
    {"chunk_id": "chunk_encryption", "score": 0.44, "rrf_score": 0.031},
    {"chunk_id": "chunk_key_management", "score": 0.41, "rrf_score": 0.029}
  ],
  "latency_ms": {
    "embedding": 14,
    "search": 3,
    "fusion": 1
  },
  "abstained": false
}
```

### Why Strategy B Wins

Strategy B improves recall by generating semantically related query variants that better align with embedding-space neighborhoods. Dense transformer embeddings encode meaning — "peak load", "traffic surge", and "high concurrency" map to nearby regions in vector space. RRF fusion increases robustness by aggregating evidence across multiple retrieval passes while preserving ranking diversity. Strategy A misses chunks that use different vocabulary for the same concept; Strategy B recovers them through semantic expansion.

## Setup

```bash
pip install -r requirements.txt
python3 run_benchmark.py
```

## Usage

```bash
# Run benchmark
python3 run_benchmark.py

# Run tests (70 tests, ~7s)
pytest tests/ -v

# Start API (optional)
uvicorn src.api.app:app --reload
```

## API Endpoints

```
POST /retrieve  → {"query": str, "strategy": "raw"|"enhanced", "include_trace": false}
GET  /health    ← {"status": "ok"}
```

## Vertex AI Production Migration

| Local Assessment | Production GCP |
|-----------------|----------------|
| SentenceTransformers (all-MiniLM-L6-v2) | Vertex textembedding-gecko |
| FAISS IndexFlatIP | Vertex AI Matching Engine |
| Local benchmark | Vertex Eval / custom pipelines |
| Local files | GCS |
| Mock expander | Gemini 2.5 Flash |
| Python CLI | Cloud Run API |
| Local traces | Cloud Logging + BigQuery |

## Future Production Enhancements

This project focuses on retrieval engineering fundamentals and controlled benchmarking. In a production environment, the architecture would evolve in several areas:

### Hybrid Retrieval (Dense + Sparse)

Current retrieval uses dense semantic embeddings only. Production systems commonly combine dense vector retrieval (semantic similarity) with sparse lexical retrieval (BM25/keyword search). Hybrid retrieval improves recall for product names, IDs, acronyms, and domain-specific terminology. A production implementation would use Vertex AI Matching Engine + Elasticsearch/OpenSearch with RRF fusion across dense and sparse retrievers.

### Cross-Encoder Reranking

The current pipeline performs bi-encoder retrieval only. A production retrieval stack would typically: (1) retrieve top-N candidates via ANN search, (2) rerank candidates using a cross-encoder model (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`, Cohere Rerank, `bge-reranker-large`), (3) return top-K grounded chunks for generation. This improves ranking precision at the cost of additional latency (~50–200ms per query-document pair).

### Full RAG Generation Pipeline

This assessment intentionally focuses on retrieval quality and benchmarking. A production RAG system would additionally include grounded answer synthesis, citation generation, hallucination detection, response validation, context compression, and token-budget optimization using models such as Gemini 2.5 Flash/Pro with structured prompting and semantic caching.

### Enterprise Security and Multi-Tenant Isolation

Enterprise deployments require tenant-aware retrieval, ACL filtering before retrieval, row-level authorization, PII masking/redaction, audit logging, and encryption key rotation policies. These concerns become critical in internal enterprise knowledge systems.

### Retrieval Observability and Evaluation

The current system includes retrieval traces and offline benchmarking. Production retrieval systems expand observability with embedding drift monitoring, retrieval regression detection, ANN recall monitoring, latency histograms, online evaluation pipelines, and human feedback loops via Cloud Logging, BigQuery telemetry, and Vertex AI Evaluation.

### Scalable ANN Infrastructure

The current implementation uses `FAISS IndexFlatIP` for deterministic exact retrieval. At scale (>1M chunks), production systems migrate toward IVF indexes, HNSW graphs, Product Quantization (PQ), or managed infrastructure such as Vertex AI Matching Engine — trading recall for latency, memory footprint, and operational simplicity.

## Benchmark Limitations

This is a controlled evaluation corpus (15 chunks, 6 queries). Metrics are **directional, not statistically significant**. Production evaluation requires hundreds of labeled queries, inter-annotator agreement, bootstrap confidence intervals, and online A/B testing.
