"""Semantic retrieval REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.ai_engine.reranking.cross_encoder_reranker import Reranker, RerankingRetriever
from app.ai_engine.retrieval.bm25_retriever import BM25Retriever
from app.ai_engine.retrieval.hybrid_retriever import HybridRetriever
from app.ai_engine.retrieval.semantic_retriever import SemanticRetriever
from app.api.dependencies import get_db, get_reranker, get_semantic_retriever
from app.application.schemas.retrieval import (
    RetrievalSearchRequest,
    RetrievalSearchResponse,
)
from app.core.exceptions import DocuMindError
from app.infrastructure.database.repositories import SQLAlchemyChunkRepository

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Perform dense, BM25, or hybrid retrieval with optional cross-encoder reranking",
)
def search_passages(
    payload: RetrievalSearchRequest,
    dense_retriever: SemanticRetriever = Depends(get_semantic_retriever),
    session: Session = Depends(get_db),
    reranker: Reranker = Depends(get_reranker),
) -> RetrievalSearchResponse:
    if not payload.query.strip():
        raise DocuMindError(
            "Search query cannot be blank.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="empty_query",
        )

    if payload.strategy == "bm25":
        retriever = BM25Retriever(chunk_repo=SQLAlchemyChunkRepository(session))
    elif payload.strategy == "hybrid":
        retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=BM25Retriever(chunk_repo=SQLAlchemyChunkRepository(session)),
        )
    else:
        retriever = dense_retriever

    if payload.use_reranker:
        retriever = RerankingRetriever(base_retriever=retriever, reranker=reranker)

    result = retriever.retrieve(
        payload.query,
        top_k=payload.top_k,
        collection_id=payload.collection_id,
        document_ids=payload.document_ids,
        score_threshold=payload.score_threshold,
    )
    return RetrievalSearchResponse.from_domain(result)
