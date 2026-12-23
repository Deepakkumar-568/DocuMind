"""Dense semantic retriever backed by EmbeddingProvider and VectorStoreRepository."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.domain.interfaces.embedding import EmbeddingProvider
from app.domain.interfaces.vector_store import VectorStoreRepository

_WS_RE = re.compile(r"\s+")


def _normalize_for_dedup(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class RetrievedPassage:
    """A single ranked passage returned by retrieval with citation metadata."""

    rank: int
    chunk_id: str
    document_id: str
    collection_id: str
    text: str
    score: float
    source_location: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResponse:
    """Structured output returned by a retriever including timing and debug info."""

    query: str
    strategy: str
    passages: list[RetrievedPassage]
    retrieval_latency_ms: float
    debug: dict[str, Any] = field(default_factory=dict)


class SemanticRetriever:
    """Dense vector retriever performing cosine search, filtering, and deduplication."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStoreRepository,
    ) -> None:
        self._embeddings = embedding_provider
        self._vector_store = vector_store

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> RetrievalResponse:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        start = time.perf_counter()
        embed_start = time.perf_counter()
        query_embedding = self._embeddings.embed_query(cleaned_query)
        embed_ms = (time.perf_counter() - embed_start) * 1000.0

        # Over-fetch slightly so duplicate removal doesn't starve requested top_k.
        fetch_k = min(max(top_k * 2, top_k + 5), 100)
        search_start = time.perf_counter()
        raw_results = self._vector_store.search(
            query_embedding,
            top_k=fetch_k,
            collection_id=collection_id,
            document_ids=document_ids,
            score_threshold=score_threshold,
        )
        search_ms = (time.perf_counter() - search_start) * 1000.0

        deduped: list[RetrievedPassage] = []
        seen_chunk_ids: set[str] = set()
        seen_texts: set[str] = set()
        duplicates_removed = 0

        for result in raw_results:
            norm_text = _normalize_for_dedup(result.text)
            if result.chunk_id in seen_chunk_ids or norm_text in seen_texts:
                duplicates_removed += 1
                continue
            seen_chunk_ids.add(result.chunk_id)
            seen_texts.add(norm_text)
            deduped.append(
                RetrievedPassage(
                    rank=len(deduped) + 1,
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    collection_id=result.collection_id,
                    text=result.text,
                    score=result.score,
                    source_location=result.metadata,
                )
            )
            if len(deduped) >= top_k:
                break

        total_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResponse(
            query=cleaned_query,
            strategy="dense_vector",
            passages=deduped,
            retrieval_latency_ms=round(total_ms, 2),
            debug={
                "embedding_model": self._embeddings.model_name,
                "embedding_latency_ms": round(embed_ms, 2),
                "vector_search_latency_ms": round(search_ms, 2),
                "raw_candidates": len(raw_results),
                "duplicates_removed": duplicates_removed,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "collection_id": collection_id,
                "document_ids": document_ids,
            },
        )
