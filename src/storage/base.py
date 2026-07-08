"""Vector store protocol and shared data types."""

from dataclasses import dataclass
from typing import List, Protocol


@dataclass
class ChunkMetadata:
    """Metadata stored alongside each chunk vector.

    NOTE: 'topic' is NOT here. Topic labels live in debug_only/topic_map.json.
    No src/ module may import or reference topic labels.
    """
    chunk_id: str
    paragraph_index: int
    content_hash: str
    embedding_version: str


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with its similarity score."""
    chunk_id: str
    text: str
    score: float
    metadata: ChunkMetadata
