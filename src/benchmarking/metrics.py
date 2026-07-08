"""IR evaluation metrics with graded relevance support.

Pure functions — no side effects, no imports from retrieval layer.
"""

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class FailureCategory(Enum):
    """Failure classification for diagnostic purposes."""
    SEMANTIC_MISS = "embedding didn't capture concept"
    LEXICAL_GAP = "exact keyword/identifier not matched"
    RANKING_FAILURE = "relevant chunk retrieved but ranked too low"
    QUERY_AMBIGUITY = "query maps to multiple unrelated concepts"


@dataclass
class EvaluationMetrics:
    """Complete metrics for a single query evaluation."""
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    hit_rate_at_k: float
    k: int
    retrieved_relevant: List[str] = field(default_factory=list)
    retrieved_irrelevant: List[str] = field(default_factory=list)
    failure_category: Optional[FailureCategory] = None


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Fraction of relevant items found in top-k. Returns 0.0 if no relevant exist."""
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & set(relevant_ids)) / len(relevant_ids)


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Fraction of top-k items that are relevant. Returns 0.0 if k=0."""
    if k == 0 or not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    return sum(1 for r in top_k if r in relevant_set) / k


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """1/rank of first relevant item. Returns 0.0 if none found.

    MRR = 1/rank_of_first_relevant. Only first relevant counts.
    Explicit 0.0 if no relevant chunk in top-K (undefined-safe).
    """
    relevant_set = set(relevant_ids)
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: List[str],
    relevance_map: Dict[str, int],
    k: int,
) -> float:
    """NDCG@K with graded relevance.

    DCG@K = sum(rel_i / log2(i + 1)) for i in 1..K
    NDCG@K = DCG@K / IDCG@K
    Returns 0.0 if IDCG=0.
    """
    top_k = retrieved_ids[:k]

    # DCG
    dcg = 0.0
    for i, chunk_id in enumerate(top_k, start=1):
        rel = relevance_map.get(chunk_id, 0)
        dcg += rel / math.log2(i + 1)

    # IDCG — perfect ranking
    ideal_rels = sorted(relevance_map.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels, start=1):
        idcg += rel / math.log2(i + 1)

    if idcg == 0:
        return 0.0
    return dcg / idcg


def hit_rate_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Binary: 1.0 if at least one relevant item in top-k, else 0.0."""
    top_k = set(retrieved_ids[:k])
    return 1.0 if top_k & set(relevant_ids) else 0.0


def abstention_rate(flags: List[bool]) -> float:
    """Fraction of queries where the system abstained."""
    if not flags:
        return 0.0
    return sum(flags) / len(flags)


def classify_failure(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
) -> Optional[FailureCategory]:
    """Classify retrieval failure type."""
    if not relevant_ids:
        return None  # Abstention query — no failure expected

    top_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    found = top_k & relevant_set

    if len(found) == len(relevant_set):
        return None  # Perfect recall

    # Any relevant in full list but not in top-k?
    all_retrieved = set(retrieved_ids)
    in_full = all_retrieved & relevant_set
    if in_full and not found:
        return FailureCategory.RANKING_FAILURE

    if not found:
        return FailureCategory.SEMANTIC_MISS

    # Partial recall — some found, some not
    return FailureCategory.RANKING_FAILURE


def evaluate_retrieval(
    retrieved_ids: List[str],
    relevance_map: Dict[str, int],
    k: int,
) -> EvaluationMetrics:
    """Compute all metrics for a single query."""
    relevant_ids = list(relevance_map.keys())
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    return EvaluationMetrics(
        recall_at_k=recall_at_k(retrieved_ids, relevant_ids, k),
        precision_at_k=precision_at_k(retrieved_ids, relevant_ids, k),
        mrr=reciprocal_rank(retrieved_ids, relevant_ids),
        ndcg_at_k=ndcg_at_k(retrieved_ids, relevance_map, k),
        hit_rate_at_k=hit_rate_at_k(retrieved_ids, relevant_ids, k),
        k=k,
        retrieved_relevant=[r for r in top_k if r in relevant_set],
        retrieved_irrelevant=[r for r in top_k if r not in relevant_set],
        failure_category=classify_failure(retrieved_ids, relevant_ids, k),
    )
