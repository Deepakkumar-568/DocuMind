"""API tests for the DocuMind health endpoint."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.infrastructure.database.session import DatabaseManager


def test_health_endpoint_returns_healthy(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers

    data = response.json()
    assert data["status"] == "healthy"
    assert data["app_name"] == "DocuMind"
    assert data["database"] == "ok"
    assert data["vector_store_mode"] == "local"
    assert "version" in data
    assert "environment" in data
    assert "ollama_base_url" in data


def test_health_endpoint_preserves_incoming_request_id(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "custom-trace-001"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "custom-trace-001"


def test_health_endpoint_returns_503_when_database_unavailable(
    client: TestClient,
) -> None:
    with patch.object(DatabaseManager, "check_connection", return_value=False):
        response = client.get("/health")

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["database"] == "unavailable"
