"""CLI entry point: ingest -> benchmark -> report."""

import logging
import sys

sys.path.insert(0, ".")

from data.corpus import CORPUS
from src.embeddings.local import LocalEmbeddingService
from src.storage.faiss_store import FAISSVectorStore
from src.ingestion.pipeline import IngestionPipeline
from src.query_expansion.expander import MultiQueryExpander
from src.retrieval.raw_retriever import RawRetriever
from src.retrieval.enhanced_retriever import EnhancedRetriever
from src.benchmarking.benchmark import RetrievalBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-5s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("Semantic RAG Engine — Benchmark Runner")
    logger.info("=" * 60)

    # 1. Initialize
    emb = LocalEmbeddingService()
    store = FAISSVectorStore(dimension=emb.dimension, debug=True)

    # 2. Ingest
    pipe = IngestionPipeline(emb, store)
    stats = pipe.ingest(CORPUS)
    logger.info("Ingestion: %d chunks, avg=%d chars", stats.total_chunks, stats.avg_chunk_chars)

    # 3. Initialize retrievers
    raw = RawRetriever(emb, store)
    enhanced = EnhancedRetriever(emb, store, MultiQueryExpander())

    # 4. Run benchmark
    benchmark = RetrievalBenchmark(raw, enhanced)
    report = benchmark.run()

    # 5. Generate + write report
    markdown = RetrievalBenchmark.generate_markdown(report)
    with open("retrieval_benchmark.md", "w") as f:
        f.write(markdown)
    logger.info("Report written to retrieval_benchmark.md")

    # 6. Print summary
    print("\n" + "=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)
    print(f"{'Metric':<20} {'Strategy A':>12} {'Strategy B':>12} {'Delta':>10}")
    print("-" * 70)
    for k in report.aggregate_a:
        a = report.aggregate_a[k]
        b = report.aggregate_b[k]
        d = report.deltas[k]
        print(f"{k:<20} {a:>12.3f} {b:>12.3f} {d:>+10.3f}")
    print("-" * 70)
    print(f"Abstention Rate:     A={report.abstention_rate_a:.2f}  B={report.abstention_rate_b:.2f}")

    # 7. Save store
    store.save("artifacts/")
    logger.info("Store saved to artifacts/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
