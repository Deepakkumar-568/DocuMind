"""Abstract vector store contract.

Keeping Qdrant behind this interface allows seamless migration from local
persistent disk storage (Phases 3–7) to Dockerized Qdrant (Phase 8) or any
alternative vector database without modifying application services.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VectorRecord:
    """A single embedded chunk record stored in the vector database."""

    chunk_id: str
    document_id: str
    collection_id: str
    text: str
    embedding: list[float]
    embedding_model: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VectorSearchResult:
    """A ranked passage returned by vector similarity search."""

    chunk_id: str
    document_id: str
    collection_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStoreRepository(ABC):
    """Repository interface for vector persistence and semantic search."""

    @abstractmethod
    def ensure_collection(self, vector_size: int) -> None:
        """Create or validate the backing vector collection for `vector_size`."""

    @abstractmethod
    def upsert(self, records: list[VectorRecord]) -> int:
        """Insert or update vector records, validating dimensions. Returns count written."""

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        """Return top-K similar records respecting optional metadata filters."""

    @abstractmethod
    def delete_by_document(self, document_id: str) -> None:
        """Delete all vectors belonging to a document."""

    @abstractmethod
    def delete_by_collection(self, collection_id: str) -> None:
        """Delete all vectors belonging to a collection."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the vector store backend is reachable and healthy."""

    def close(self) -> None:
        """Release underlying connections or local file locks (no-op by default)."""
        return None
