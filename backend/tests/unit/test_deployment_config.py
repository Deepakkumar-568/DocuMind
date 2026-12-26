"""Static validation tests for Docker Compose, Dockerfiles, and security hygiene."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[3]


def test_docker_compose_wires_services_persistence_and_native_ollama() -> None:
    compose = yaml.safe_load((ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"qdrant", "backend", "frontend"}.issubset(services.keys())

    # Qdrant persistent volume & healthcheck.
    assert any("qdrant_data:/qdrant/storage" in v for v in services["qdrant"]["volumes"])
    assert "healthcheck" in services["qdrant"]

    # Backend uses remote Qdrant, CPU embeddings (no MPS inside Docker), native macOS Ollama.
    be_env = services["backend"]["environment"]
    assert be_env["QDRANT_MODE"] == "remote"
    assert be_env["QDRANT_URL"] == "http://qdrant:6333"
    assert be_env["EMBEDDING_DEVICE"] == "cpu"
    assert "host.docker.internal:11434" in be_env["OLLAMA_BASE_URL"]
    assert "host.docker.internal:host-gateway" in services["backend"]["extra_hosts"]
    assert services["backend"]["depends_on"]["qdrant"]["condition"] == "service_healthy"
    assert any("documind_data:/app/data" in v for v in services["backend"]["volumes"])
    assert not any("./data" in v for v in services["backend"]["volumes"])
    assert services["backend"]["ports"] == ["${BACKEND_PORT:-8001}:8000"]
    assert services["frontend"]["ports"] == ["${FRONTEND_PORT:-8502}:8501"]
    assert services["qdrant"]["ports"] == ["${QDRANT_PORT:-6333}:6333"]

    # Frontend talks only to backend service and depends on healthy backend.
    assert services["frontend"]["environment"]["DOCUMIND_API_URL"] == "http://backend:8000"
    assert services["frontend"]["depends_on"]["backend"]["condition"] == "service_healthy"


def test_dockerfiles_use_non_root_user_and_healthchecks() -> None:
    for df_name in ("Dockerfile", "Dockerfile.frontend"):
        content = (ROOT_DIR / df_name).read_text(encoding="utf-8")
        assert "USER documind" in content
        assert "HEALTHCHECK" in content
        assert "python:3.12-slim" in content

    fe_content = (ROOT_DIR / "Dockerfile.frontend").read_text(encoding="utf-8")
    assert "--server.enableCORS=true" in fe_content
    assert "--server.enableXsrfProtection=true" in fe_content


def test_env_example_and_gitignore_protect_secrets() -> None:
    env_example = (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
    assert "sk-" not in env_example
    assert "DOCKER_OLLAMA_BASE_URL=http://host.docker.internal:11434" in env_example

    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert ".venv/" in gitignore
    assert "data/qdrant/*" in gitignore
