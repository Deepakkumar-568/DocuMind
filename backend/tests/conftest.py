"""Shared Pytest fixtures for DocuMind backend tests."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_embedding_provider, get_llm_provider, get_tokenizer
from app.core.config import Settings
from app.domain.interfaces.embedding import EmbeddingProvider
from app.domain.interfaces.llm import LLMMessage, LLMProvider, LLMResponse
from app.main import create_app


class FakeLLMProvider(LLMProvider):
    """Deterministic mocked LLM provider for offline unit and API tests."""

    def __init__(self, response_text: str = "Answer grounded in evidence [S1].") -> None:
        self._response_text = response_text
        self.calls: list[list[LLMMessage]] = []

    @property
    def model_name(self) -> str:
        return "fake-llm-v1"

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 768,
    ) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(
            content=self._response_text,
            model_name=self.model_name,
            generation_latency_ms=12.5,
            prompt_tokens=120,
            completion_tokens=20,
        )

    def health_check(self) -> bool:
        return True


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic, zero-download bag-of-tokens hash embedder (dim=32) for tests."""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    @property
    def model_name(self) -> str:
        return "fake-hash-embedder-v1"

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def max_seq_length(self) -> int:
        return 512

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = [t.strip(".,;:!?()[]{}\"'").lower() for t in text.split()]
        for tok in tokens:
            if not tok:
                continue
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % self._dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            norm = 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class FakeWordTokenizer:
    """Fast, deterministic word-level tokenizer mimicking BERT special tokens."""

    def __init__(self, max_seq_length: int = 512, special_tokens_count: int = 2) -> None:
        self._max_seq_length = max_seq_length
        self._special_tokens_count = special_tokens_count
        self._vocab: dict[str, int] = {}
        self._inv_vocab: dict[int, str] = {}

    @property
    def max_seq_length(self) -> int:
        return self._max_seq_length

    @property
    def special_tokens_count(self) -> int:
        return self._special_tokens_count

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for token in text.split():
            if token not in self._vocab:
                idx = len(self._vocab) + 1
                self._vocab[token] = idx
                self._inv_vocab[idx] = token
            ids.append(self._vocab[token])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self._inv_vocab.get(i, "") for i in token_ids if i in self._inv_vocab)

    def count_total_tokens(self, text: str) -> int:
        return len(self.encode(text)) + self._special_tokens_count


@pytest.fixture
def fake_tokenizer() -> FakeWordTokenizer:
    return FakeWordTokenizer()


@pytest.fixture
def fake_embeddings() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated test settings pointing at temporary directories and DB."""
    db_file = tmp_path / "test_documind.db"
    return Settings(
        environment="testing",
        debug=True,
        log_level="WARNING",
        database_url=f"sqlite:///{db_file}",
        upload_dir=str(tmp_path / "uploads"),
        processed_dir=str(tmp_path / "processed"),
        qdrant_mode="local",
        qdrant_local_path=str(tmp_path / "qdrant"),
        max_upload_size_mb=1,
    )


@pytest.fixture
def client(
    test_settings: Settings,
    fake_tokenizer: FakeWordTokenizer,
    fake_embeddings: FakeEmbeddingProvider,
    fake_llm: FakeLLMProvider,
) -> Generator[TestClient, None, None]:
    """Yield a FastAPI TestClient wired to isolated DB/Qdrant and fake models."""
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_tokenizer] = lambda: fake_tokenizer
    app.dependency_overrides[get_embedding_provider] = lambda: fake_embeddings
    app.dependency_overrides[get_llm_provider] = lambda: fake_llm
    with TestClient(app) as test_client:
        yield test_client
