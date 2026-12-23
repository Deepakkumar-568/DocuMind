"""Hybrid Dense + BM25 retrieval using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import time
from typing import Any

from app.ai_engine.retrieval.bm25_retriever import BM25Retriever
from app.ai_engine.retrieval.semantic_retriever import (
    RetrievalResponse,
    RetrievedPassage,
    SemanticRetriever,
    _normalize_for_dedup,
)


class HybridRetriever:
    """Fuses dense cosine similarity and BM25 lexical rankings using RRF.

    Formula:
        RRF(d) = sum_r (weight_r / (rrf_k + rank_r(d)))

    Using rank-based fusion avoids mixing incompatible raw score scales
    (bounded cosine scores vs unbounded BM25 scores).
    """

    def __init__(
        self,
        *,
        dense_retriever: SemanticRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")
        self._dense = dense_retriever
        self._bm25 = bm25_retriever
        self._rrf_k = rrf_k
        self._dense_weight = dense_weight
        self._bm25_weight = bm25_weight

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
        candidate_k = min(max(top_k * 3, 15), 100)

        dense_res = self._dense.retrieve(
            cleaned_query,
            top_k=candidate_k,
            collection_id=collection_id,
            document_ids=document_ids,
        )
        bm25_res = self._bm25.retrieve(
            cleaned_query,
            top_k=candidate_k,
            collection_id=collection_id,
            document_ids=document_ids,
        )

        fused_scores: dict[str, float] = {}
        passages_by_id: dict[str, RetrievedPassage] = {}
        ranks_debug: dict[str, dict[str, Any]] = {}

        for rank, passage in enumerate(dense_res.passages, start=1):
            cid = passage.chunk_id
            fused_scores[cid] = fused_scores.get(cid, 0.0) + self._dense_weight / (
                self._rrf_k + rank
            )
            passages_by_id.setdefault(cid, passage)
            ranks_debug.setdefault(cid, {})["dense_rank"] = rank
            ranks_debug[cid]["dense_score"] = round(passage.score, 4)

        for rank, passage in enumerate(bm25_res.passages, start=1):
            cid = passage.chunk_id
            fused_scores[cid] = fused_scores.get(cid, 0.0) + self._bm25_weight / (
                self._rrf_k + rank
            )
            passages_by_id.setdefault(cid, passage)
            ranks_debug.setdefault(cid, {})["bm25_rank"] = rank
            ranks_debug[cid]["bm25_score"] = round(passage.score, 4)

        ordered_ids = sorted(
            fused_scores.keys(),
            key=lambda cid: fused_scores[cid],
            reverse=True,
        )

        passages: list[RetrievedPassage] = []
        seen_texts: set[str] = set()
        for cid in ordered_ids:
            rrf_score = fused_scores[cid]
            if score_threshold is not None and rrf_score < score_threshold:
                continue
            item = passages_by_id[cid]
            norm_text = _normalize_for_dedup(item.text)
            if norm_text in seen_texts:
                continue
            seen_texts.add(norm_text)
            passages.append(
                RetrievedPassage(
                    rank=len(passages) + 1,
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    collection_id=item.collection_id,
                    text=item.text,
                    score=rrf_score,
                    source_location=item.source_location,
                )
            )
            if len(passages) >= top_k:
                break

        total_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResponse(
            query=cleaned_query,
            strategy="hybrid_rrf",
            passages=passages,
            retrieval_latency_ms=round(total_ms, 2),
            debug={
                "rrf_k": self._rrf_k,
                "dense_weight": self._dense_weight,
                "bm25_weight": self._bm25_weight,
                "dense_candidates": len(dense_res.passages),
                "bm25_candidates": len(bm25_res.passages),
                "dense_latency_ms": dense_res.retrieval_latency_ms,
                "bm25_latency_ms": bm25_res.retrieval_latency_ms,
                "top_ranks": {p.chunk_id: ranks_debug.get(p.chunk_id, {}) for p in passages},
            },
        )
