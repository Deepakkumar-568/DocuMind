"""Unit tests for application configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_default_settings_are_valid() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_name == "DocuMind"
    assert settings.qdrant_mode == "local"
    assert settings.chunk_overlap_tokens < settings.chunk_size_tokens
    assert settings.cors_origins_list == [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]


def test_cors_origins_parses_whitespace_and_ignores_blanks() -> None:
    settings = Settings(
        _env_file=None,
        cors_origins=" http://localhost:8501 , , https://example.com ",
    )
    assert settings.cors_origins_list == [
        "http://localhost:8501",
        "https://example.com",
    ]


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        Settings(
            _env_file=None,
            chunk_size_tokens=200,
            chunk_overlap_tokens=200,
        )


def test_remote_qdrant_requires_http_url() -> None:
    with pytest.raises(ValidationError, match="qdrant_url"):
        Settings(
            _env_file=None,
            qdrant_mode="remote",
            qdrant_url="qdrant:6333",
        )


def test_invalid_ollama_url_rejected() -> None:
    with pytest.raises(ValidationError, match="ollama_base_url"):
        Settings(_env_file=None, ollama_base_url="localhost:11434")


def test_ensure_runtime_directories_creates_paths(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'nested' / 'documind.db'}",
        upload_dir=str(tmp_path / "uploads"),
        processed_dir=str(tmp_path / "processed"),
        qdrant_mode="local",
        qdrant_local_path=str(tmp_path / "qdrant"),
    )
    settings.ensure_runtime_directories()
    assert (tmp_path / "uploads").is_dir()
    assert (tmp_path / "processed").is_dir()
    assert (tmp_path / "qdrant").is_dir()
    assert (tmp_path / "nested").is_dir()
