"""Ground truth labels for retrieval evaluation.

EVALUATION ONLY — query -> {chunk_id: graded_relevance}.
NO debug topics. Topic mapping lives in debug_only/topic_map.json.
"""

# Graded relevance: 3=highly relevant, 2=relevant, 1=marginally relevant
GROUND_TRUTH = {
    "How does the system handle peak load?": {
        "chunk_autoscaling": 3,
        "chunk_load_balancing": 2,
        "chunk_caching": 1,
    },
    "What happens when a downstream service fails?": {
        "chunk_circuit_breaker": 3,
        "chunk_fault_tolerance": 2,
        "chunk_retry_logic": 1,
    },
    "How is sensitive data protected in transit and at rest?": {
        "chunk_encryption": 3,
        "chunk_access_control": 2,
        "chunk_key_management": 1,
    },
    "How does the platform recover from cascading failures?": {
        "chunk_circuit_breaker": 3,
        "chunk_fault_tolerance": 3,
        "chunk_retry_logic": 2,
    },
    "How are API requests authenticated and authorized?": {
        "chunk_access_control": 3,
        "chunk_encryption": 2,
        "chunk_key_management": 1,
    },
    # Abstention query — no relevant chunks exist in corpus
    "How does the blockchain consensus engine validate transactions?": {},
}
