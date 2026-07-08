# Retrieval Benchmark Report

> **Statistical Disclaimer:** With 6 queries and 15 chunks, metrics are directional, not statistically significant. Production evaluation requires hundreds of labeled queries.

## Per-Query Results

### Query: "How does the system handle peak load?"

| Metric | Strategy A (Raw) | Strategy B (Enhanced) |
|--------|----------------:|---------------------:|
| Recall@3 | 0.667 | 0.667 |
| Precision@3 | 0.667 | 0.667 |
| MRR | 1.000 | 1.000 |
| NDCG@3 | 0.895 | 0.817 |
| HitRate@3 | 1.000 | 1.000 |

**Strategy A failure:** relevant chunk retrieved but ranked too low

**Strategy B failure:** relevant chunk retrieved but ranked too low

**Strategy A:** chunks=['chunk_autoscaling', 'chunk_load_balancing', 'chunk_observability'] | latency=21.8ms | filtered=0

**Strategy B expansions:** ['horizontal pod autoscaling during traffic surges and burst absorption', 'request distribution and load balancing under concurrent demand', 'cache amplification and throughput scaling for high traffic periods']
**Strategy B:** chunks=['chunk_load_balancing', 'chunk_autoscaling'] | latency=24.1ms | filtered=1

---

### Query: "What happens when a downstream service fails?"

| Metric | Strategy A (Raw) | Strategy B (Enhanced) |
|--------|----------------:|---------------------:|
| Recall@3 | 0.667 | 1.000 |
| Precision@3 | 0.667 | 1.000 |
| MRR | 1.000 | 1.000 |
| NDCG@3 | 0.607 | 0.817 |
| HitRate@3 | 1.000 | 1.000 |

**Strategy A failure:** relevant chunk retrieved but ranked too low

**Strategy A:** chunks=['chunk_retry_logic', 'chunk_circuit_breaker'] | latency=3.6ms | filtered=1

**Strategy B expansions:** ['circuit breaker patterns preventing cascading service outages', 'fault tolerance through redundancy automated failover and degradation', 'retry logic with exponential backoff and dead letter queues']
**Strategy B:** chunks=['chunk_retry_logic', 'chunk_circuit_breaker', 'chunk_fault_tolerance'] | latency=34.6ms | filtered=0

---

### Query: "How is sensitive data protected in transit and at rest?"

| Metric | Strategy A (Raw) | Strategy B (Enhanced) |
|--------|----------------:|---------------------:|
| Recall@3 | 0.333 | 1.000 |
| Precision@3 | 0.333 | 1.000 |
| MRR | 1.000 | 1.000 |
| NDCG@3 | 0.630 | 0.973 |
| HitRate@3 | 1.000 | 1.000 |

**Strategy A failure:** relevant chunk retrieved but ranked too low

**Strategy A:** chunks=['chunk_encryption'] | latency=3.7ms | filtered=2

**Strategy B expansions:** ['AES encryption TLS mutual authentication for data protection', 'access control OAuth JWT role-based authorization mechanisms', 'cryptographic key lifecycle management HSM rotation policies']
**Strategy B:** chunks=['chunk_encryption', 'chunk_key_management', 'chunk_access_control'] | latency=11.5ms | filtered=0

---

### Query: "How does the platform recover from cascading failures?"

| Metric | Strategy A (Raw) | Strategy B (Enhanced) |
|--------|----------------:|---------------------:|
| Recall@3 | 0.667 | 1.000 |
| Precision@3 | 0.667 | 1.000 |
| MRR | 1.000 | 1.000 |
| NDCG@3 | 0.723 | 0.978 |
| HitRate@3 | 1.000 | 1.000 |

**Strategy A failure:** relevant chunk retrieved but ranked too low

**Strategy A:** chunks=['chunk_fault_tolerance', 'chunk_retry_logic'] | latency=3.9ms | filtered=1

**Strategy B expansions:** ['circuit breaker state machine open closed half-open recovery', 'automated failover fault tolerance graceful degradation procedures', 'retry orchestration bulkhead isolation failure containment strategies']
**Strategy B:** chunks=['chunk_fault_tolerance', 'chunk_retry_logic', 'chunk_circuit_breaker'] | latency=10.9ms | filtered=0

---

### Query: "How are API requests authenticated and authorized?"

| Metric | Strategy A (Raw) | Strategy B (Enhanced) |
|--------|----------------:|---------------------:|
| Recall@3 | 0.333 | 0.667 |
| Precision@3 | 0.333 | 0.667 |
| MRR | 1.000 | 1.000 |
| NDCG@3 | 0.630 | 0.895 |
| HitRate@3 | 1.000 | 1.000 |

**Strategy A failure:** relevant chunk retrieved but ranked too low

**Strategy B failure:** relevant chunk retrieved but ranked too low

**Strategy A:** chunks=['chunk_access_control', 'chunk_api_gateway'] | latency=15.6ms | filtered=1

**Strategy B expansions:** ['OAuth 2.0 PKCE JWT token validation centralized authorization', 'role-based access control RBAC API gateway request signing', 'endpoint encryption mutual TLS certificate rotation security']
**Strategy B:** chunks=['chunk_access_control', 'chunk_encryption', 'chunk_api_gateway'] | latency=22.7ms | filtered=0

---

### Query: "How does the blockchain consensus engine validate transactions?"

| Metric | Strategy A (Raw) | Strategy B (Enhanced) |
|--------|----------------:|---------------------:|
| Recall@3 | 0.000 | 0.000 |
| Precision@3 | 0.000 | 0.000 |
| MRR | 0.000 | 0.000 |
| NDCG@3 | 0.000 | 0.000 |
| HitRate@3 | 0.000 | 0.000 |

**Strategy A:** chunks=[] | latency=4.0ms | filtered=3

**Strategy B expansions:** ['distributed ledger consensus protocol mechanisms validation', 'blockchain transaction verification proof algorithms', 'cryptographic consensus proof of work stake validation']
**Strategy B:** chunks=[] | latency=35.7ms | filtered=3

---

## Aggregate Comparison (Delta Table)

| Metric | Strategy A | Strategy B | Δ (delta) | % Change |
|--------|----------:|----------:|----------:|---------:|
| recall@k | 0.444 | 0.722 | +0.278 | +62.5% |
| precision@k | 0.444 | 0.722 | +0.278 | +62.5% |
| mrr | 0.833 | 0.833 | +0.000 | +0.0% |
| ndcg@k | 0.581 | 0.747 | +0.166 | +28.5% |
| hit_rate@k | 0.833 | 0.833 | +0.000 | +0.0% |

**Abstention Rate:** A=0.17, B=0.00

## Methodology

- **Strategy A:** Raw cosine similarity search (direct embedding)
- **Strategy B:** Multi-query expansion (3 variants) + weighted RRF fusion (k=60, weights=[1.0, 0.9, 0.8])
- **Thresholding:** Semantic similarity score (not RRF score), dual-condition abstention
- **Ground truth:** Graded relevance (3/2/1), chunk-level evaluation
- **Normalization:** L2 normalization owned exclusively by VectorStore
- **Dedup:** Per-variant dedup before RRF scoring
- **Embedding:** Deterministic TF-IDF hash projection (simulates sentence-transformers)