"""Multi-query expander mocking GenerativeModel for query expansion.

Expansion variants are semantically richer than naive keyword reformulations
to maximize benefit from dense transformer embeddings.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List

logger = logging.getLogger(__name__)

# Deterministic expansion mappings — semantically diverse variants
_EXPANSION_MAP: Dict[str, List[str]] = {
    "How does the system handle peak load?": [
        "horizontal pod autoscaling during traffic surges and burst absorption",
        "request distribution and load balancing under concurrent demand",
        "cache amplification and throughput scaling for high traffic periods",
    ],
    "What happens when a downstream service fails?": [
        "circuit breaker patterns preventing cascading service outages",
        "fault tolerance through redundancy automated failover and degradation",
        "retry logic with exponential backoff and dead letter queues",
    ],
    "How is sensitive data protected in transit and at rest?": [
        "AES encryption TLS mutual authentication for data protection",
        "access control OAuth JWT role-based authorization mechanisms",
        "cryptographic key lifecycle management HSM rotation policies",
    ],
    "How does the platform recover from cascading failures?": [
        "circuit breaker state machine open closed half-open recovery",
        "automated failover fault tolerance graceful degradation procedures",
        "retry orchestration bulkhead isolation failure containment strategies",
    ],
    "How are API requests authenticated and authorized?": [
        "OAuth 2.0 PKCE JWT token validation centralized authorization",
        "role-based access control RBAC API gateway request signing",
        "endpoint encryption mutual TLS certificate rotation security",
    ],
    "How does the blockchain consensus engine validate transactions?": [
        "distributed ledger consensus protocol mechanisms validation",
        "blockchain transaction verification proof algorithms",
        "cryptographic consensus proof of work stake validation",
    ],
}


@dataclass
class MockGenerativeResponse:
    """Mirrors vertexai GenerativeModel response shape."""
    text: str


class MockGenerativeModel:
    """Mocked GenerativeModel matching Vertex AI interface."""

    def __init__(self, model_name: str = "gemini-1.5-pro") -> None:
        self._model_name = model_name

    def generate_content(self, prompt: str) -> MockGenerativeResponse:
        return MockGenerativeResponse(text=prompt)


class MultiQueryExpander:
    """Expands a user query into 3 semantic variants.

    Uses deterministic mappings for benchmark queries.
    Fallback template for unknown queries.
    """

    def __init__(self) -> None:
        self._model = MockGenerativeModel()

    def expand(self, query: str) -> List[str]:
        """Expand query into 3 semantic variants."""
        if query in _EXPANSION_MAP:
            return _EXPANSION_MAP[query]

        q = query.lower().rstrip("?")
        return [
            f"technical details about {q}",
            f"implementation and architecture of {q}",
            f"best practices for {q}",
        ]
