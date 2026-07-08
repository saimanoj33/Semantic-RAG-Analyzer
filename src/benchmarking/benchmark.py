"""Benchmark orchestrator: run strategies, evaluate, generate report."""

import logging
from dataclasses import dataclass, field
from typing import Dict, List

from src.benchmarking.ground_truth import GROUND_TRUTH
from src.benchmarking.metrics import (
    EvaluationMetrics, abstention_rate, evaluate_retrieval,
)
from src.config import TOP_K
from src.retrieval.base import RetrievalTrace
from src.retrieval.raw_retriever import RawRetriever
from src.retrieval.enhanced_retriever import EnhancedRetriever

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    query: str
    strategy_a_metrics: EvaluationMetrics
    strategy_b_metrics: EvaluationMetrics
    strategy_a_trace: RetrievalTrace
    strategy_b_trace: RetrievalTrace


@dataclass
class BenchmarkReport:
    query_results: List[QueryResult] = field(default_factory=list)
    aggregate_a: Dict[str, float] = field(default_factory=dict)
    aggregate_b: Dict[str, float] = field(default_factory=dict)
    deltas: Dict[str, float] = field(default_factory=dict)
    abstention_rate_a: float = 0.0
    abstention_rate_b: float = 0.0


class RetrievalBenchmark:
    """Run both strategies on all ground truth queries and evaluate."""

    def __init__(self, raw: RawRetriever, enhanced: EnhancedRetriever,
                 top_k: int = TOP_K) -> None:
        self._raw = raw
        self._enhanced = enhanced
        self._k = top_k

    def run(self) -> BenchmarkReport:
        report = BenchmarkReport()
        abs_a, abs_b = [], []
        all_a, all_b = [], []

        for query, rel_map in GROUND_TRUTH.items():
            logger.info("Benchmarking: %s", query[:60])

            resp_a, trace_a = self._raw.retrieve(query)
            resp_b, trace_b = self._enhanced.retrieve(query)

            ids_a = [r.chunk_id for r in resp_a.results]
            ids_b = [r.chunk_id for r in resp_b.results]

            m_a = evaluate_retrieval(ids_a, rel_map, self._k)
            m_b = evaluate_retrieval(ids_b, rel_map, self._k)

            report.query_results.append(QueryResult(
                query=query, strategy_a_metrics=m_a, strategy_b_metrics=m_b,
                strategy_a_trace=trace_a, strategy_b_trace=trace_b))

            abs_a.append(resp_a.abstained)
            abs_b.append(resp_b.abstained)
            all_a.append(m_a)
            all_b.append(m_b)

        def _agg(mlist: List[EvaluationMetrics]) -> Dict[str, float]:
            n = len(mlist)
            return {
                "recall@k": sum(m.recall_at_k for m in mlist) / n,
                "precision@k": sum(m.precision_at_k for m in mlist) / n,
                "mrr": sum(m.mrr for m in mlist) / n,
                "ndcg@k": sum(m.ndcg_at_k for m in mlist) / n,
                "hit_rate@k": sum(m.hit_rate_at_k for m in mlist) / n,
            }

        report.aggregate_a = _agg(all_a)
        report.aggregate_b = _agg(all_b)
        report.abstention_rate_a = abstention_rate(abs_a)
        report.abstention_rate_b = abstention_rate(abs_b)
        report.deltas = {
            k: report.aggregate_b[k] - report.aggregate_a[k]
            for k in report.aggregate_a
        }
        return report

    @staticmethod
    def generate_markdown(report: BenchmarkReport) -> str:
        lines = [
            "# Retrieval Benchmark Report\n",
            "> **Statistical Disclaimer:** With 6 queries and 15 chunks, "
            "metrics are directional, not statistically significant. "
            "Production evaluation requires hundreds of labeled queries.\n",
        ]

        # Per-query results
        lines.append("## Per-Query Results\n")
        for qr in report.query_results:
            lines.append(f"### Query: \"{qr.query}\"\n")
            lines.append("| Metric | Strategy A (Raw) | Strategy B (Enhanced) |")
            lines.append("|--------|----------------:|---------------------:|")
            ma, mb = qr.strategy_a_metrics, qr.strategy_b_metrics
            lines.append(f"| Recall@{ma.k} | {ma.recall_at_k:.3f} | {mb.recall_at_k:.3f} |")
            lines.append(f"| Precision@{ma.k} | {ma.precision_at_k:.3f} | {mb.precision_at_k:.3f} |")
            lines.append(f"| MRR | {ma.mrr:.3f} | {mb.mrr:.3f} |")
            lines.append(f"| NDCG@{ma.k} | {ma.ndcg_at_k:.3f} | {mb.ndcg_at_k:.3f} |")
            lines.append(f"| HitRate@{ma.k} | {ma.hit_rate_at_k:.3f} | {mb.hit_rate_at_k:.3f} |")

            if ma.failure_category:
                lines.append(f"\n**Strategy A failure:** {ma.failure_category.value}")
            if mb.failure_category:
                lines.append(f"\n**Strategy B failure:** {mb.failure_category.value}")

            # Trace details
            ta = qr.strategy_a_trace
            tb = qr.strategy_b_trace
            lines.append(f"\n**Strategy A:** chunks={ta.retrieved_chunk_ids} | "
                         f"latency={ta.latency_ms:.1f}ms | filtered={ta.applied_filter_count}")
            if tb.expanded_queries:
                lines.append(f"\n**Strategy B expansions:** {tb.expanded_queries}")
            lines.append(f"**Strategy B:** chunks={tb.retrieved_chunk_ids} | "
                         f"latency={tb.latency_ms:.1f}ms | filtered={tb.applied_filter_count}")
            lines.append("\n---\n")

        # Delta table
        lines.append("## Aggregate Comparison (Delta Table)\n")
        lines.append("| Metric | Strategy A | Strategy B | Δ (delta) | % Change |")
        lines.append("|--------|----------:|----------:|----------:|---------:|")
        for k in report.aggregate_a:
            a = report.aggregate_a[k]
            b = report.aggregate_b[k]
            d = report.deltas[k]
            pct = (d / a * 100) if a > 0 else 0
            lines.append(f"| {k} | {a:.3f} | {b:.3f} | {d:+.3f} | {pct:+.1f}% |")

        lines.append(f"\n**Abstention Rate:** A={report.abstention_rate_a:.2f}, "
                     f"B={report.abstention_rate_b:.2f}\n")

        # Methodology
        lines.append("## Methodology\n")
        lines.append("- **Strategy A:** Raw cosine similarity search (direct embedding)")
        lines.append("- **Strategy B:** Multi-query expansion (3 variants) + "
                     "weighted RRF fusion (k=60, weights=[1.0, 0.9, 0.8])")
        lines.append("- **Thresholding:** Semantic similarity score (not RRF score), "
                     "dual-condition abstention")
        lines.append("- **Ground truth:** Graded relevance (3/2/1), chunk-level evaluation")
        lines.append("- **Normalization:** L2 normalization owned exclusively by VectorStore")
        lines.append("- **Dedup:** Per-variant dedup before RRF scoring")
        lines.append("- **Embedding:** Deterministic TF-IDF hash projection "
                     "(simulates sentence-transformers)")

        return "\n".join(lines)
