"""Unit tests for native Ollama LLMProvider error handling, client reuse, and timing parsing."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.core.exceptions import ServiceUnavailableError
from app.domain.interfaces.llm import LLMMessage
from app.infrastructure.external_services.ollama_client import OllamaLLMProvider


def test_ollama_provider_parses_chat_response_tokens_and_timings() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen2.5:3b-instruct",
        "message": {"role": "assistant", "content": "  Six layers [S1].  "},
        "prompt_eval_count": 210,
        "eval_count": 14,
        "done_reason": "stop",
        "load_duration": 500_000_000,
        "prompt_eval_duration": 180_000_000,
        "eval_duration": 420_000_000,
        "total_duration": 1_100_000_000,
    }
    mock_client = MagicMock()
    mock_client.is_closed = False
    mock_client.post.return_value = mock_resp

    provider = OllamaLLMProvider(
        base_url="http://localhost:11434",
        model_name="qwen2.5:3b-instruct",
        keep_alive="10m",
        num_ctx=4096,
    )
    with patch("app.infrastructure.external_services.ollama_client.httpx.Client", return_value=mock_client):
        res = provider.generate([LLMMessage(role="user", content="How many layers?")])
        # Second call reuses the same client without constructing a new one.
        res2 = provider.generate([LLMMessage(role="user", content="Follow-up?")])

    assert res.content == "Six layers [S1]."
    assert res.model_name == "qwen2.5:3b-instruct"
    assert res.prompt_tokens == 210
    assert res.completion_tokens == 14
    assert res.generation_latency_ms >= 0.0
    assert res.raw_metadata["load_duration_ms"] == pytest.approx(500.0)
    assert res.raw_metadata["prompt_eval_duration_ms"] == pytest.approx(180.0)
    assert res.raw_metadata["eval_duration_ms"] == pytest.approx(420.0)
    assert mock_client.post.call_count == 2
    sent_payload = mock_client.post.call_args.kwargs["json"]
    assert sent_payload["keep_alive"] == "10m"
    assert sent_payload["options"]["num_ctx"] == 4096
    assert res2.content == "Six layers [S1]."

    provider.close()
    assert mock_client.close.called


def test_ollama_provider_raises_service_unavailable_on_errors() -> None:
    provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="missing-model")

    # Connection failure
    conn_client = MagicMock()
    conn_client.is_closed = False
    conn_client.post.side_effect = httpx.ConnectError("refused")
    with patch("app.infrastructure.external_services.ollama_client.httpx.Client", return_value=conn_client):
        with pytest.raises(ServiceUnavailableError, match="Unable to reach Ollama"):
            provider.generate([LLMMessage(role="user", content="hi")])

    # 404 model not found (fresh provider since client is reused across calls)
    nf_provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="missing-model")
    not_found = MagicMock()
    not_found.status_code = 404
    nf_client = MagicMock()
    nf_client.is_closed = False
    nf_client.post.return_value = not_found
    with patch("app.infrastructure.external_services.ollama_client.httpx.Client", return_value=nf_client):
        with pytest.raises(ServiceUnavailableError, match="ollama pull"):
            nf_provider.generate([LLMMessage(role="user", content="hi")])

    # Timeout (fresh provider)
    to_provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="missing-model")
    timeout_client = MagicMock()
    timeout_client.is_closed = False
    timeout_client.post.side_effect = httpx.TimeoutException("timed out")
    with patch("app.infrastructure.external_services.ollama_client.httpx.Client", return_value=timeout_client):
        with pytest.raises(ServiceUnavailableError, match="timed out"):
            to_provider.generate([LLMMessage(role="user", content="hi")])
