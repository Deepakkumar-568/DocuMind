"""Abstract embedding provider contract keeping embedding models replaceable."""

from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Interface for text-to-vector embedding generators.

    Implementations must ensure document embeddings and query embeddings are
    compatible (same model family, dimensionality, and normalization scheme).
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier/version string of the underlying embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output embedding vector dimensionality."""

    @property
    @abstractmethod
    def max_seq_length(self) -> int:
        """Maximum input token sequence length supported by the model."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of document chunks."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a user search query."""
