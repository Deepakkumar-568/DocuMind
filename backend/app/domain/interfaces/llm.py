"""Abstract LLM provider contract keeping inference backends replaceable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LLMMessage:
    """Role-tagged message passed to an LLM provider."""

    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMResponse:
    """Normalized completion payload returned by an LLM provider."""

    content: str
    model_name: str
    generation_latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Interface for local or remote chat-completion LLM integrations."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier."""

    @abstractmethod
    def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 768,
    ) -> LLMResponse:
        """Generate a completion for the given conversation messages."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the LLM service is reachable."""
