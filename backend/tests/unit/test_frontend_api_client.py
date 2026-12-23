"""Unit tests for the Streamlit frontend HTTP API client."""

from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import MagicMock

import httpx
import pytest

from frontend.utils.api_client import APIClientError, DocuMindAPIClient


def test_api_client_parses_structured_backend_error() -> None:
    mock_resp = httpx.Response(
        status_code=409,
        json={"error": {"code": "duplicate_entity", "message": "Already exists."}},
    )
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.request.return_value = mock_resp
    client = DocuMindAPIClient("http://test", http_client=mock_http)

    with pytest.raises(APIClientError) as exc_info:
        client.create_collection("Papers")

    assert exc_info.value.status_code == 409
    assert exc_info.value.error_code == "duplicate_entity"
    assert exc_info.value.message == "Already exists."


def test_api_client_maps_timeout_and_connection_errors() -> None:
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.request.side_effect = httpx.TimeoutException("slow")
    client = DocuMindAPIClient("http://test", timeout_seconds=5, http_client=mock_http)

    with pytest.raises(APIClientError, match="timed out") as exc1:
        client.list_documents()
    assert exc1.value.error_code == "timeout"

    mock_http.request.side_effect = httpx.ConnectError("refused")
    with pytest.raises(APIClientError, match="Cannot reach") as exc2:
        client.list_documents()
    assert exc2.value.error_code == "backend_unreachable"


def test_api_client_returns_degraded_health_on_503() -> None:
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.get.return_value = httpx.Response(
        status_code=503,
        json={"status": "degraded", "database": "ok", "vector_store": "unavailable"},
    )
    client = DocuMindAPIClient("http://test", http_client=mock_http)
    health = client.get_health()
    assert health["status"] == "degraded"
    assert health["vector_store"] == "unavailable"


def test_api_client_streams_ndjson_summarization_events() -> None:
    lines = [
        json.dumps({"event": "plan", "detail_level_used": "fast", "batches_total": 2}),
        "",
        json.dumps({"event": "batch", "index": 1, "total": 2, "latency_ms": 1200}),
        json.dumps({"event": "done", "result": {"summary": "Final summary [S1]."}}),
    ]
    fake_stream_resp = MagicMock()
    fake_stream_resp.status_code = 200
    fake_stream_resp.iter_lines.return_value = iter(lines)

    @contextmanager
    def _fake_stream(method: str, path: str, **kwargs):
        assert method == "POST"
        assert path == "/api/v1/research/summarize/stream"
        assert kwargs["json"]["detail_level"] == "fast"
        yield fake_stream_resp

    mock_http = MagicMock(spec=httpx.Client)
    mock_http.stream.side_effect = _fake_stream

    client = DocuMindAPIClient("http://test", research_timeout_seconds=180, http_client=mock_http)
    events = list(
        client.summarize_documents_stream(
            document_ids=["doc-1"],
            mode="single",
            detail_level="fast",
        )
    )
    assert [e["event"] for e in events] == ["plan", "batch", "done"]
    assert events[-1]["result"]["summary"] == "Final summary [S1]."


def test_api_client_stream_maps_timeout_cleanly() -> None:
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.stream.side_effect = httpx.TimeoutException("read timeout")
    client = DocuMindAPIClient("http://test", research_timeout_seconds=15, http_client=mock_http)

    with pytest.raises(APIClientError, match="timed out") as exc:
        list(client.summarize_documents_stream(document_ids=["doc-1"]))
    assert exc.value.error_code == "timeout"
