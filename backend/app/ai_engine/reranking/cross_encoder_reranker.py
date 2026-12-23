"""Optional cross-encoder reranker (`BAAI/bge-reranker-base`) with lazy loading."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from app.ai_engine.embeddings.sentence_transformer_provider import _resolve_device
from app.ai_engine.retrieval.semantic_retriever import (
    RetrievalResponse,
    RetrievedPassage,
)
from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)


class Reranker(ABC):
    """Replaceable interface for query-passage pair rerankers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the reranking model."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        *,
        top_k: int,
    ) -> list[RetrievedPassage]:
        """Re-score and return top-K passages in descending relevance order."""


class CrossEncoderReranker(Reranker):
    """Scores concatenated (query, passage) pairs jointly via `CrossEncoder`.

    Kept optional and lazy-loaded because `BAAI/bge-reranker-base` adds ~1.1 GB
    memory and per-candidate forward-pass latency.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: str = "auto",
        batch_size: int = 16,
    ) -> None:
        self._model_name = model_name
        self._requested_device = device
        self._batch_size = max(1, batch_size)
        self._resolved_device: str | None = None
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        if self._resolved_device is None:
            self._ensure_loaded()
        return self._resolved_device or "cpu"

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        resolved = _resolve_device(self._requested_device)
        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker '%s' on '%s'...", self._model_name, resolved)
            model = CrossEncoder(self._model_name, device=resolved)
        except Exception as exc:
            if resolved == "mps":
                logger.warning("Reranker failed on MPS (%s); retrying on CPU.", exc)
                try:
                    from sentence_transformers import CrossEncoder

                    resolved = "cpu"
                    model = CrossEncoder(self._model_name, device="cpu")
                except Exception as cpu_exc:
                    raise ServiceUnavailableError(
                        f"Failed to load reranker '{self._model_name}': {cpu_exc}"
                    ) from cpu_exc
            else:
                raise ServiceUnavailableError(
                    f"Failed to load reranker '{self._model_name}': {exc}"
                ) from exc

        self._model = model
        self._resolved_device = resolved
        return model

    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        *,
        top_k: int,
    ) -> list[RetrievedPassage]:
        if not passages or top_k <= 0:
            return []
        model = self._ensure_loaded()
        pairs = [(query, p.text) for p in passages]
        try:
            raw_scores = model.predict(
                pairs,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise ServiceUnavailableError(f"Reranking failed: {exc}") from exc

        scored = sorted(
            zip(passages, [float(s) for s in raw_scores], strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            RetrievedPassage(
                rank=idx,
                chunk_id=p.chunk_id,
                document_id=p.document_id,
                collection_id=p.collection_id,
                text=p.text,
                score=score,
                source_location=p.source_location,
            )
            for idx, (p, score) in enumerate(scored[:top_k], start=1)
        ]


class RerankingRetriever:
    """Decorates any base retriever with second-stage cross-encoder reranking."""

    def __init__(
        self,
        *,
        base_retriever: Any,
        reranker: Reranker,
        candidate_multiplier: int = 4,
    ) -> None:
        self._base = base_retriever
        self._reranker = reranker
        self._candidate_multiplier = max(2, candidate_multiplier)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> RetrievalResponse:
        start = time.perf_counter()
        candidate_k = min(max(top_k * self._candidate_multiplier, 15), 50)
        base_res = self._base.retrieve(
            query,
            top_k=candidate_k,
            collection_id=collection_id,
            document_ids=document_ids,
        )

        rerank_start = time.perf_counter()
        reranked = self._reranker.rerank(query, base_res.passages, top_k=top_k)
        rerank_ms = (time.perf_counter() - rerank_start) * 1000.0
        if score_threshold is not None:
            reranked = [p for p in reranked if p.score >= score_threshold]
            reranked = [
                RetrievedPassage(
                    rank=idx,
                    chunk_id=p.chunk_id,
                    document_id=p.document_id,
                    collection_id=p.collection_id,
                    text=p.text,
                    score=p.score,
                    source_location=p.source_location,
                )
                for idx, p in enumerate(reranked, start=1)
            ]

        total_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResponse(
            query=base_res.query,
            strategy=f"{base_res.strategy}+rerank",
            passages=reranked,
            retrieval_latency_ms=round(total_ms, 2),
            debug={
                **base_res.debug,
                "reranker_model": self._reranker.model_name,
                "rerank_latency_ms": round(rerank_ms, 2),
                "candidates_reranked": len(base_res.passages),
            },
        )
