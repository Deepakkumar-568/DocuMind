"""Request and response schemas for semantic retrieval endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.ai_engine.retrieval.semantic_retriever import (
    RetrievalResponse as RetrievalDomainResponse,
)


class RetrievalSearchRequest(BaseModel):
    """Query payload for dense, BM25, or hybrid retrieval (+ optional reranking)."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    collection_id: str | None = None
    document_ids: list[str] | None = None
    score_threshold: float | None = Field(default=None, ge=-100.0, le=100.0)
    strategy: Literal["dense", "bm25", "hybrid"] = "dense"
    use_reranker: bool = False


class RetrievedPassageSchema(BaseModel):
    """A single ranked passage with source-specific citation metadata."""

    rank: int
    chunk_id: str
    document_id: str
    collection_id: str
    text: str
    score: float
    source_location: dict[str, Any]


class RetrievalSearchResponse(BaseModel):
    """Structured semantic search response with timing and debug trace."""

    query: str
    strategy: str
    passages: list[RetrievedPassageSchema]
    retrieval_latency_ms: float
    debug: dict[str, Any]

    @classmethod
    def from_domain(cls, response: RetrievalDomainResponse) -> "RetrievalSearchResponse":
        return cls(
            query=response.query,
            strategy=response.strategy,
            passages=[
                RetrievedPassageSchema(
                    rank=p.rank,
                    chunk_id=p.chunk_id,
                    document_id=p.document_id,
                    collection_id=p.collection_id,
                    text=p.text,
                    score=round(p.score, 6),
                    source_location=p.source_location,
                )
                for p in response.passages
            ],
            retrieval_latency_ms=response.retrieval_latency_ms,
            debug=response.debug,
        )
