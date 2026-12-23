"""FastAPI application factory and lifecycle configuration."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.chat import router as chat_router
from app.api.routes.collections import router as collections_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.research import router as research_router
from app.api.routes.retrieval import router as retrieval_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger, request_id_ctx
from app.infrastructure.database.session import DatabaseManager
from app.infrastructure.storage.local_storage import LocalFileStorage
from app.infrastructure.vector_store.qdrant_store import QdrantVectorStoreRepository

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure a FastAPI application instance.

    Using a factory function makes testing clean and isolated: tests can pass
    custom `Settings` (such as a temporary SQLite database) without mutating
    global module state.
    """
    app_settings = settings or get_settings()
    configure_logging(log_level=app_settings.log_level, log_format=app_settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app_settings.ensure_runtime_directories()
        db_manager = DatabaseManager(app_settings)
        db_manager.init_db()
        app.state.db_manager = db_manager
        app.state.file_storage = LocalFileStorage(app_settings.upload_dir)
        vector_store = QdrantVectorStoreRepository(
            mode=app_settings.qdrant_mode,
            collection_name=app_settings.qdrant_collection_name,
            local_path=app_settings.qdrant_local_path,
            url=app_settings.qdrant_url,
        )
        app.state.vector_store = vector_store
        app.state.tokenizer = None
        app.state.embedding_provider = None
        app.state.reranker = None
        app.state.llm_provider = None
        logger.info(
            "Starting %s v%s (env=%s, qdrant_mode=%s)",
            app_settings.app_name,
            app_settings.app_version,
            app_settings.environment,
            app_settings.qdrant_mode,
        )
        try:
            yield
        finally:
            llm_provider = getattr(app.state, "llm_provider", None)
            if llm_provider is not None and hasattr(llm_provider, "close"):
                llm_provider.close()
            vector_store.close()
            db_manager.dispose()
            logger.info("Shutdown complete for %s", app_settings.app_name)

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "Private AI-powered document intelligence and Retrieval-Augmented "
            "Generation (RAG) backend."
        ),
        lifespan=lifespan,
    )
    app.state.settings = app_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid4().hex
        token = request_id_ctx.set(req_id)
        try:
            response: Response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(collections_router, prefix=app_settings.api_v1_prefix)
    app.include_router(documents_router, prefix=app_settings.api_v1_prefix)
    app.include_router(retrieval_router, prefix=app_settings.api_v1_prefix)
    app.include_router(chat_router, prefix=app_settings.api_v1_prefix)
    app.include_router(research_router, prefix=app_settings.api_v1_prefix)

    return app


app = create_app()
