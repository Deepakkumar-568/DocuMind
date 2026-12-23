"""Native macOS Ollama REST adapter implementing LLMProvider.

Uses `httpx` directly against Ollama's `/api/chat` and `/api/tags` endpoints
so no extra SDK wrapper is required and timeouts/errors stay explicit.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger
from app.domain.interfaces.llm import LLMMessage, LLMProvider, LLMResponse

logger = get_logger(__name__)


class OllamaLLMProvider(LLMProvider):
    """LLMProvider backed by a native Ollama daemon (`http://localhost:11434`)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5:3b-instruct",
        timeout_seconds: int = 60,
        keep_alive: str | None = "10m",
        num_ctx: int | None = 4096,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._keep_alive = keep_alive
        self._num_ctx = num_ctx
        self._client: httpx.Client | None = None

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_client(self) -> httpx.Client:
        if self._client is None or getattr(self._client, "is_closed", False):
            self._client = httpx.Client(timeout=self._timeout_seconds)
        return self._client

    def close(self) -> None:
        """Close the reusable HTTP client cleanly on shutdown."""
        if self._client is not None and not getattr(self._client, "is_closed", False):
            self._client.close()
            self._client = None

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 768,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("Cannot invoke Ollama with an empty message list.")

        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if self._num_ctx is not None:
            options["num_ctx"] = self._num_ctx

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": options,
        }
        if self._keep_alive is not None:
            payload["keep_alive"] = self._keep_alive

        url = f"{self._base_url}/api/chat"
        start = time.perf_counter()
        try:
            client = self._get_client()
            response = client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            self.close()
            raise ServiceUnavailableError(
                f"Ollama request timed out after {self._timeout_seconds}s at {self._base_url}."
            ) from exc
        except httpx.HTTPError as exc:
            self.close()
            raise ServiceUnavailableError(
                f"Unable to reach Ollama at {self._base_url}: {exc}"
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0

        if response.status_code == 404:
            raise ServiceUnavailableError(
                f"Ollama model '{self._model_name}' not found. Run `ollama pull {self._model_name}`."
            )
        if response.status_code >= 400:
            raise ServiceUnavailableError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            data = response.json()
            content = str(data["message"]["content"]).strip()
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Malformed response payload from Ollama: {exc}"
            ) from exc

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        load_ms = round(float(data.get("load_duration") or 0.0) / 1e6, 2)
        prompt_eval_ms = round(float(data.get("prompt_eval_duration") or 0.0) / 1e6, 2)
        eval_ms = round(float(data.get("eval_duration") or 0.0) / 1e6, 2)
        total_ms = round(float(data.get("total_duration") or 0.0) / 1e6, 2)
        logger.info(
            "Ollama generate model=%s prompt_toks=%s comp_toks=%s load_ms=%.1f prompt_ms=%.1f gen_ms=%.1f wall_ms=%.1f",
            self._model_name,
            prompt_tokens,
            completion_tokens,
            load_ms,
            prompt_eval_ms,
            eval_ms,
            latency_ms,
        )
        return LLMResponse(
            content=content,
            model_name=str(data.get("model", self._model_name)),
            generation_latency_ms=round(latency_ms, 2),
            prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
            raw_metadata={
                "done_reason": data.get("done_reason"),
                "load_duration_ms": load_ms,
                "prompt_eval_duration_ms": prompt_eval_ms,
                "eval_duration_ms": eval_ms,
                "total_duration_ms": total_ms,
                "total_duration_ns": data.get("total_duration"),
            },
        )

    def list_models(self) -> list[dict[str, Any]]:
        """Query Ollama `/api/tags` for installed models and digests."""
        try:
            with httpx.Client(timeout=min(self._timeout_seconds, 10)) as client:
                resp = client.get(f"{self._base_url}/api/tags")
                resp.raise_for_status()
                return list(resp.json().get("models", []))
        except Exception as exc:
            logger.warning("Failed to list Ollama models from %s: %s", self._base_url, exc)
            return []

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self._base_url}/api/tags")
                return resp.status_code == 200
        except Exception as exc:
            logger.warning("Ollama health check failed at %s: %s", self._base_url, exc)
            return False
