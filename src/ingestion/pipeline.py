"""Ingestion pipeline: corpus -> chunks -> embeddings -> FAISS index."""

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import List

from src.config import EMBEDDING_VERSION, MAX_CHUNK_CHARS
from src.embeddings.base import EmbeddingService
from src.storage.base import ChunkMetadata
from src.storage.faiss_store import FAISSVectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestionStats:
    """Statistics from the ingestion pipeline."""
    total_chunks: int
    avg_chunk_chars: float
    max_chunk_chars: int
    min_chunk_chars: int
    total_chars: int


def _content_hash(text: str) -> str:
    """SHA-256 hash of text content (first 16 hex chars)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _split_oversized(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    """Split oversized text at sentence boundaries."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) + 1 > max_chars and current:
            chunks.append(current.strip())
            current = sent
        else:
            current = f"{current} {sent}".strip() if current else sent
    if current:
        chunks.append(current.strip())
    return chunks if chunks else [text]


class IngestionPipeline:
    """Orchestrates corpus ingestion into the vector store.

    Flow: paragraphs -> chunking -> embedding -> sorted upsert.
    Enforces deterministic chunk ordering for index/metadata consistency.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: FAISSVectorStore,
    ) -> None:
        self._emb = embedding_service
        self._store = vector_store

    def ingest(self, corpus: List[dict]) -> IngestionStats:
        """Ingest corpus into the vector store.

        Each entry: {"chunk_id": str, "text": str}
        """
        all_ids: List[str] = []
        all_texts: List[str] = []
        all_meta: List[ChunkMetadata] = []

        for idx, entry in enumerate(corpus):
            chunk_id = entry["chunk_id"]
            text = entry["text"]
            sub_chunks = _split_oversized(text)

            for sub_idx, sub_text in enumerate(sub_chunks):
                cid = chunk_id if len(sub_chunks) == 1 else f"{chunk_id}_sub{sub_idx}"
                all_ids.append(cid)
                all_texts.append(sub_text)
                all_meta.append(ChunkMetadata(
                    chunk_id=cid,
                    paragraph_index=idx,
                    content_hash=_content_hash(sub_text),
                    embedding_version=EMBEDDING_VERSION,
                ))

        # Sort by chunk_id for deterministic FAISS index ordering
        order = sorted(range(len(all_ids)), key=lambda i: all_ids[i])
        all_ids = [all_ids[i] for i in order]
        all_texts = [all_texts[i] for i in order]
        all_meta = [all_meta[i] for i in order]

        logger.info("Embedding %d chunks...", len(all_ids))
        vectors = self._emb.embed_batch(all_texts)

        # Upsert into vector store
        self._store.add(all_ids, vectors, all_meta, all_texts)

        char_lens = [len(t) for t in all_texts]
        stats = IngestionStats(
            total_chunks=len(all_ids),
            avg_chunk_chars=sum(char_lens) / len(char_lens),
            max_chunk_chars=max(char_lens),
            min_chunk_chars=min(char_lens),
            total_chars=sum(char_lens),
        )
        logger.info("Ingestion complete: %s", stats)
        return stats
