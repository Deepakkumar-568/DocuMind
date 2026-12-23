"""Service health and readiness endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel

from app.api.dependencies import get_app_settings, get_db_manager, get_vector_store
from app.core.config import Settings
from app.domain.interfaces.vector_store import VectorStoreRepository
from app.infrastructure.database.session import DatabaseManager

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Structured health check response payload."""

    status: Literal["healthy", "degraded"]
    app_name: str
    version: str
    environment: str
    database: Literal["ok", "unavailable"]
    vector_store: Literal["ok", "unavailable"]
    vector_store_mode: Literal["local", "remote"]
    ollama_base_url: str


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check backend health, database, and vector store connectivity",
)
def health_check(
    response: Response,
    settings: Settings = Depends(get_app_settings),
    db_manager: DatabaseManager = Depends(get_db_manager),
    vector_store: VectorStoreRepository = Depends(get_vector_store),
) -> HealthResponse:
    """Verify the API is running and backing stores are reachable."""
    db_ok = db_manager.check_connection()
    vs_ok = vector_store.health_check()
    if not (db_ok and vs_ok):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="healthy" if (db_ok and vs_ok) else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        database="ok" if db_ok else "unavailable",
        vector_store="ok" if vs_ok else "unavailable",
        vector_store_mode=settings.qdrant_mode,
        ollama_base_url=settings.ollama_base_url,
    )
