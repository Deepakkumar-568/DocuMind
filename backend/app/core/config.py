"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated configuration for DocuMind.

    All external service hosts, model identifiers, and filesystem paths live
    here so business logic never hardcodes environment-specific values.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "DocuMind"
    app_version: str = "0.1.0"
    environment: Literal["development", "testing", "staging", "production"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["text", "json"] = "text"

    # Security & CORS (stored as comma-separated string to keep `.env` simple)
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)

    # Relational database (SQLite default; PostgreSQL optional)
    database_url: str = "sqlite:///./data/documind.db"

    # Local file storage
    upload_dir: str = "./data/uploads"
    processed_dir: str = "./data/processed"

    # Vector store (Qdrant) — local persistent disk in Phases 3–7, remote in Phase 8
    qdrant_mode: Literal["local", "remote"] = "local"
    qdrant_local_path: str = "./data/qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "documind_chunks"

    # Native macOS Ollama LLM service
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b-instruct"
    ollama_timeout_seconds: int = Field(default=60, ge=5, le=600)
    ollama_keep_alive: str = "10m"
    ollama_num_ctx: int = Field(default=4096, ge=1024, le=32768)

    # Research analysis summarization tuning (laptop-friendly sequential batching)
    research_timeout_seconds: int = Field(default=240, ge=30, le=600)
    summary_batch_tokens: int = Field(default=2400, ge=512, le=6000)
    summary_fast_max_chunks: int = Field(default=18, ge=6, le=60)
    summary_map_max_tokens: int = Field(default=240, ge=100, le=600)
    summary_reduce_max_tokens: int = Field(default=640, ge=200, le=1200)

    # Embedding & reranking (consumed in Phases 3 and 6)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_device: Literal["auto", "cpu", "mps"] = "auto"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    enable_reranker: bool = False
    reranker_model_name: str = "BAAI/bge-reranker-base"

    # Tokenizer-aware chunking parameters (embedding model hard limit is 512 tokens)
    chunk_size_tokens: int = Field(default=380, ge=64, le=490)
    chunk_overlap_tokens: int = Field(default=60, ge=0, le=200)

    @model_validator(mode="after")
    def validate_cross_field_rules(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be strictly less than chunk_size_tokens"
            )
        if self.qdrant_mode == "remote" and not self.qdrant_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                "qdrant_url must start with http:// or https:// when qdrant_mode is 'remote'"
            )
        if not self.ollama_base_url.startswith(("http://", "https://")):
            raise ValueError("ollama_base_url must start with http:// or https://")
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_runtime_directories(self) -> None:
        """Create local runtime directories if they do not exist."""
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.processed_dir).mkdir(parents=True, exist_ok=True)
        if self.qdrant_mode == "local":
            Path(self.qdrant_local_path).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            raw_path = self.database_url.removeprefix("sqlite:///")
            if raw_path and raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
