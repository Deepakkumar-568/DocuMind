"""Shared FastAPI dependency injection providers."""

from __future__ import annotations

from collections.abc import Generator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.ai_engine.chunking.tokenizer_chunker import (
    ChunkingConfig,
    HuggingFaceTokenizer,
    TextTokenizer,
)
from app.ai_engine.embeddings.sentence_transformer_provider import (
    SentenceTransformerEmbeddingProvider,
)
from app.ai_engine.reranking.cross_encoder_reranker import CrossEncoderReranker, Reranker
from app.ai_engine.retrieval.bm25_retriever import BM25Retriever
from app.ai_engine.retrieval.hybrid_retriever import HybridRetriever
from app.ai_engine.retrieval.semantic_retriever import SemanticRetriever
from app.application.services.chat_service import ChatService
from app.application.services.document_service import DocumentService
from app.application.services.research_service import ResearchService
from app.core.config import Settings
from app.domain.interfaces.embedding import EmbeddingProvider
from app.domain.interfaces.llm import LLMProvider
from app.domain.interfaces.vector_store import VectorStoreRepository
from app.infrastructure.database.repositories import (
    SQLAlchemyChunkRepository,
    SQLAlchemyCollectionRepository,
    SQLAlchemyConversationRepository,
    SQLAlchemyDocumentRepository,
)
from app.infrastructure.database.session import DatabaseManager
from app.infrastructure.external_services.ollama_client import OllamaLLMProvider
from app.infrastructure.storage.local_storage import LocalFileStorage


def get_app_settings(request: Request) -> Settings:
    """Return the Settings instance attached to the active FastAPI app."""
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    """Return the DatabaseManager instance attached to the active FastAPI app."""
    return request.app.state.db_manager


def get_db(request: Request) -> Generator[Session, None, None]:
    """Provide a request-scoped SQLAlchemy session."""
    db_manager: DatabaseManager = request.app.state.db_manager
    yield from db_manager.session_scope()


def get_file_storage(request: Request) -> LocalFileStorage:
    """Return the configured file storage adapter."""
    return request.app.state.file_storage


def get_vector_store(request: Request) -> VectorStoreRepository:
    """Return the configured VectorStoreRepository adapter (Qdrant)."""
    return request.app.state.vector_store


def get_embedding_provider(request: Request) -> EmbeddingProvider:
    """Lazy-load and cache the configured EmbeddingProvider on app state."""
    provider: EmbeddingProvider | None = getattr(request.app.state, "embedding_provider", None)
    if provider is None:
        settings: Settings = request.app.state.settings
        provider = SentenceTransformerEmbeddingProvider(
            model_name=settings.embedding_model_name,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            query_prefix=settings.embedding_query_prefix,
        )
        request.app.state.embedding_provider = provider
    return provider


def get_tokenizer(request: Request) -> TextTokenizer:
    """Lazy-load and cache the embedding model tokenizer on app state."""
    tokenizer: TextTokenizer | None = getattr(request.app.state, "tokenizer", None)
    if tokenizer is None:
        settings: Settings = request.app.state.settings
        tokenizer = HuggingFaceTokenizer(
            model_name=settings.embedding_model_name,
            max_seq_length=512,
        )
        request.app.state.tokenizer = tokenizer
    return tokenizer


def get_document_service(
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    storage: LocalFileStorage = Depends(get_file_storage),
    tokenizer: TextTokenizer = Depends(get_tokenizer),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    vector_store: VectorStoreRepository = Depends(get_vector_store),
) -> DocumentService:
    """Assemble a request-scoped DocumentService with injected dependencies."""
    return DocumentService(
        collection_repo=SQLAlchemyCollectionRepository(session),
        document_repo=SQLAlchemyDocumentRepository(session),
        chunk_repo=SQLAlchemyChunkRepository(session),
        storage=storage,
        tokenizer=tokenizer,
        chunking_config=ChunkingConfig(
            target_chunk_tokens=settings.chunk_size_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            max_seq_tokens=512,
        ),
        max_upload_size_bytes=settings.max_upload_size_bytes,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )


def get_semantic_retriever(
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    vector_store: VectorStoreRepository = Depends(get_vector_store),
) -> SemanticRetriever:
    """Assemble the dense semantic retriever from injected providers."""
    return SemanticRetriever(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )


def get_llm_provider(request: Request) -> LLMProvider:
    """Return the configured LLMProvider instance (native macOS Ollama)."""
    provider: LLMProvider | None = getattr(request.app.state, "llm_provider", None)
    if provider is None:
        settings: Settings = request.app.state.settings
        provider = OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            keep_alive=settings.ollama_keep_alive,
            num_ctx=settings.ollama_num_ctx,
        )
        request.app.state.llm_provider = provider
    return provider


def get_chat_service(
    session: Session = Depends(get_db),
    retriever: SemanticRetriever = Depends(get_semantic_retriever),
    llm_provider: LLMProvider = Depends(get_llm_provider),
) -> ChatService:
    """Assemble a request-scoped ChatService."""
    return ChatService(
        conversation_repo=SQLAlchemyConversationRepository(session),
        retriever=retriever,
        llm_provider=llm_provider,
    )


def get_reranker(request: Request) -> Reranker:
    """Lazy-load and cache the optional cross-encoder reranker on app state."""
    reranker: Reranker | None = getattr(request.app.state, "reranker", None)
    if reranker is None:
        settings: Settings = request.app.state.settings
        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model_name,
            device=settings.embedding_device,
        )
        request.app.state.reranker = reranker
    return reranker


def get_research_service(
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    dense_retriever: SemanticRetriever = Depends(get_semantic_retriever),
    llm_provider: LLMProvider = Depends(get_llm_provider),
) -> ResearchService:
    """Assemble a request-scoped ResearchService using hybrid retrieval."""
    chunk_repo = SQLAlchemyChunkRepository(session)
    hybrid = HybridRetriever(
        dense_retriever=dense_retriever,
        bm25_retriever=BM25Retriever(chunk_repo=chunk_repo),
    )
    return ResearchService(
        document_repo=SQLAlchemyDocumentRepository(session),
        chunk_repo=chunk_repo,
        retriever=hybrid,
        llm_provider=llm_provider,
        batch_tokens=settings.summary_batch_tokens,
        fast_max_chunks=settings.summary_fast_max_chunks,
        map_max_tokens=settings.summary_map_max_tokens,
        reduce_max_tokens=settings.summary_reduce_max_tokens,
    )
