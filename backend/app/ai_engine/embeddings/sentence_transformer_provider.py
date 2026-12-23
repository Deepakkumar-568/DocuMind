"""Sentence Transformers embedding provider with lazy loading and validation."""

from __future__ import annotations

import math

from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger
from app.domain.interfaces.embedding import EmbeddingProvider

logger = get_logger(__name__)

# Official BGE v1.5 retrieval prompt recommended for short queries -> passage search.
DEFAULT_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _resolve_device(requested_device: str) -> str:
    """Resolve 'auto' to Apple Silicon MPS when available, else CPU."""
    if requested_device in ("cpu", "mps"):
        if requested_device == "mps":
            try:
                import torch

                if not torch.backends.mps.is_available():
                    logger.warning("MPS requested but unavailable; falling back to CPU.")
                    return "cpu"
            except Exception:
                return "cpu"
        return requested_device

    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _validate_and_normalize_vectors(
    vectors: list[list[float]],
    expected_dim: int,
) -> list[list[float]]:
    """Verify vector dimensions and enforce unit L2 norm."""
    normalized: list[list[float]] = []
    for vec in vectors:
        if len(vec) != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)}."
            )
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError("Embedding vector has zero or non-finite norm.")
        normalized.append([float(v / norm) for v in vec])
    return normalized


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Generates L2-normalized embeddings via `sentence-transformers`.

    Defaults to `BAAI/bge-small-en-v1.5` (384 dims, 512 max tokens). Model
    weights are lazy-loaded on first use so app startup and mocked tests stay fast.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        device: str = "auto",
        batch_size: int = 32,
        query_prefix: str = DEFAULT_BGE_QUERY_PREFIX,
    ) -> None:
        self._model_name = model_name
        self._requested_device = device
        self._batch_size = max(1, batch_size)
        self._query_prefix = query_prefix
        self._resolved_device: str | None = None
        self._model = None
        self._dimension: int | None = None
        self._max_seq_length: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        if self._resolved_device is None:
            self._ensure_loaded()
        return self._resolved_device or "cpu"

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    @property
    def max_seq_length(self) -> int:
        if self._max_seq_length is None:
            self._ensure_loaded()
        assert self._max_seq_length is not None
        return self._max_seq_length

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model

        resolved = _resolve_device(self._requested_device)
        try:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading embedding model '%s' on device='%s'...",
                self._model_name,
                resolved,
            )
            model = SentenceTransformer(self._model_name, device=resolved)
        except Exception as exc:
            if resolved == "mps":
                logger.warning(
                    "Failed to load '%s' on MPS (%s); retrying on CPU.",
                    self._model_name,
                    exc,
                )
                try:
                    from sentence_transformers import SentenceTransformer

                    resolved = "cpu"
                    model = SentenceTransformer(self._model_name, device="cpu")
                except Exception as cpu_exc:
                    raise ServiceUnavailableError(
                        f"Failed to load embedding model '{self._model_name}': {cpu_exc}"
                    ) from cpu_exc
            else:
                raise ServiceUnavailableError(
                    f"Failed to load embedding model '{self._model_name}': {exc}"
                ) from exc

        if hasattr(model, "get_embedding_dimension"):
            dim = model.get_embedding_dimension()
        else:
            dim = model.get_sentence_embedding_dimension()
        if not dim or dim <= 0:
            raise ServiceUnavailableError(
                f"Embedding model '{self._model_name}' reported invalid dimension: {dim}."
            )
        max_len = getattr(model, "max_seq_length", 512) or 512

        self._model = model
        self._resolved_device = resolved
        self._dimension = int(dim)
        self._max_seq_length = int(max_len)
        logger.info(
            "Loaded embedding model '%s' (dim=%d, max_seq=%d, device=%s)",
            self._model_name,
            self._dimension,
            self._max_seq_length,
            self._resolved_device,
        )
        return model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        try:
            raw = model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Embedding generation failed for model '{self._model_name}': {exc}"
            ) from exc

        vectors = raw.tolist()
        return _validate_and_normalize_vectors(vectors, expected_dim=self.dimension)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed empty or whitespace-only document text.")
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty.")
        prompted = f"{self._query_prefix}{cleaned}" if self._query_prefix else cleaned
        return self._encode([prompted])[0]
