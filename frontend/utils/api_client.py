"""HTTP client wrapping DocuMind's FastAPI REST endpoints.

All AI processing (extraction, chunking, embeddings, retrieval, generation,
citation validation, and safety checks) runs exclusively on the FastAPI backend.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_RESEARCH_TIMEOUT_SECONDS = 240.0


def get_api_base_url() -> str:
    """Resolve backend URL from `DOCUMIND_API_URL` environment variable."""
    return os.getenv("DOCUMIND_API_URL", DEFAULT_API_BASE_URL).rstrip("/")


class APIClientError(Exception):
    """Structured error raised when a backend request fails or returns non-2xx."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str = "api_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class DocuMindAPIClient:
    """Synchronous REST client for Streamlit pages (accepts injectable httpx.Client for tests)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        research_timeout_seconds: float = DEFAULT_RESEARCH_TIMEOUT_SECONDS,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self._timeout = timeout_seconds
        self._research_timeout = research_timeout_seconds
        self._injected_client = http_client

    def _parse_error(self, response: httpx.Response) -> APIClientError:
        code = "http_error"
        message = f"Backend returned HTTP {response.status_code}."
        try:
            body = response.json()
            err = body.get("error") if isinstance(body, dict) else None
            if isinstance(err, dict):
                code = str(err.get("code") or code)
                message = str(err.get("message") or message)
            elif isinstance(body, dict) and body.get("detail"):
                message = str(body["detail"])
        except Exception:
            if response.text:
                message = response.text[:300]
        return APIClientError(
            message,
            status_code=response.status_code,
            error_code=code,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout_override: float | None = None,
        **kwargs: Any,
    ) -> Any:
        url = f"{self.base_url}{path}"
        effective_timeout = self._timeout if timeout_override is None else timeout_override
        try:
            if self._injected_client is not None:
                response = self._injected_client.request(method, path, **kwargs)
            else:
                with httpx.Client(timeout=effective_timeout) as client:
                    response = client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIClientError(
                f"Request to DocuMind backend timed out ({effective_timeout:.0f}s).",
                error_code="timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise APIClientError(
                f"Cannot reach DocuMind backend at {self.base_url}: {exc}",
                error_code="backend_unreachable",
            ) from exc

        if response.status_code == 204:
            return None

        if response.status_code >= 400:
            raise self._parse_error(response)

        if not response.content:
            return None
        return response.json()

    # ------------------------------------------------------------------
    # Health & Service Status
    # ------------------------------------------------------------------

    def get_health(self) -> dict[str, Any]:
        """Call `/health`. Returns degraded payload even on 503 for dashboard visibility."""
        try:
            if self._injected_client is not None:
                response = self._injected_client.get("/health")
            else:
                with httpx.Client(timeout=5.0) as client:
                    response = client.get(f"{self.base_url}/health")
            if response.status_code in (200, 503):
                return dict(response.json())
            raise APIClientError(
                f"Unexpected health status HTTP {response.status_code}.",
                status_code=response.status_code,
            )
        except httpx.HTTPError as exc:
            raise APIClientError(
                f"Backend unreachable at {self.base_url}: {exc}",
                error_code="backend_unreachable",
            ) from exc

    def get_chat_status(self) -> dict[str, Any]:
        return dict(self._request("GET", "/api/v1/chat/status", timeout_override=10.0))

    # ------------------------------------------------------------------
    # Collections
    # ------------------------------------------------------------------

    def list_collections(self) -> list[dict[str, Any]]:
        return list(self._request("GET", "/api/v1/collections"))

    def create_collection(self, name: str, description: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": name.strip()}
        if description and description.strip():
            payload["description"] = description.strip()
        return dict(self._request("POST", "/api/v1/collections", json=payload))

    def delete_collection(self, collection_id: str) -> None:
        self._request("DELETE", f"/api/v1/collections/{collection_id}")

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def list_documents(
        self,
        *,
        collection_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if collection_id:
            params["collection_id"] = collection_id
        if status:
            params["status"] = status
        return list(self._request("GET", "/api/v1/documents", params=params or None))

    def upload_documents(
        self,
        *,
        collection_id: str,
        files: list[tuple[str, bytes, str]],
    ) -> dict[str, Any]:
        multipart_files = [("files", (name, data, mime)) for name, data, mime in files]
        return dict(
            self._request(
                "POST",
                "/api/v1/documents/upload",
                timeout_override=max(self._timeout, 120.0),
                data={"collection_id": collection_id},
                files=multipart_files,
            )
        )

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        return list(self._request("GET", f"/api/v1/documents/{document_id}/chunks"))

    def reprocess_document(self, document_id: str) -> dict[str, Any]:
        return dict(
            self._request(
                "POST",
                f"/api/v1/documents/{document_id}/reprocess",
                timeout_override=max(self._timeout, 120.0),
            )
        )

    def delete_document(self, document_id: str) -> None:
        self._request("DELETE", f"/api/v1/documents/{document_id}")

    # ------------------------------------------------------------------
    # Retrieval, Research Analysis & Grounded Chat
    # ------------------------------------------------------------------

    def search_passages(
        self,
        *,
        query: str,
        top_k: int = 5,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        strategy: str = "dense",
        use_reranker: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "strategy": strategy,
            "use_reranker": use_reranker,
        }
        if collection_id:
            payload["collection_id"] = collection_id
        if document_ids:
            payload["document_ids"] = document_ids
        return dict(self._request("POST", "/api/v1/retrieval/search", json=payload))

    def summarize_documents(
        self,
        *,
        document_ids: list[str],
        mode: str = "single",
        section_heading: str | None = None,
        detail_level: str = "auto",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "document_ids": document_ids,
            "mode": mode,
            "detail_level": detail_level,
        }
        if section_heading and section_heading.strip():
            payload["section_heading"] = section_heading.strip()
        return dict(
            self._request(
                "POST",
                "/api/v1/research/summarize",
                timeout_override=self._research_timeout,
                json=payload,
            )
        )

    def summarize_documents_stream(
        self,
        *,
        document_ids: list[str],
        mode: str = "single",
        section_heading: str | None = None,
        detail_level: str = "auto",
    ) -> Iterator[dict[str, Any]]:
        """Yield live NDJSON progress events from `/api/v1/research/summarize/stream`."""
        payload: dict[str, Any] = {
            "document_ids": document_ids,
            "mode": mode,
            "detail_level": detail_level,
        }
        if section_heading and section_heading.strip():
            payload["section_heading"] = section_heading.strip()

        timeout = httpx.Timeout(
            connect=10.0,
            read=self._research_timeout,
            write=30.0,
            pool=10.0,
        )
        try:
            if self._injected_client is not None:
                with self._injected_client.stream(
                    "POST",
                    "/api/v1/research/summarize/stream",
                    json=payload,
                ) as response:
                    if response.status_code >= 400:
                        response.read()
                        raise self._parse_error(response)
                    for line in response.iter_lines():
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            event = json.loads(stripped)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(event, dict):
                            yield event
            else:
                with httpx.Client(timeout=timeout) as client:
                    with client.stream(
                        "POST",
                        f"{self.base_url}/api/v1/research/summarize/stream",
                        json=payload,
                    ) as response:
                        if response.status_code >= 400:
                            response.read()
                            raise self._parse_error(response)
                        for line in response.iter_lines():
                            stripped = line.strip()
                            if not stripped:
                                continue
                            try:
                                event = json.loads(stripped)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(event, dict):
                                yield event
        except httpx.TimeoutException as exc:
            raise APIClientError(
                f"Summarization stream timed out waiting for backend ({self._research_timeout:.0f}s).",
                error_code="timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise APIClientError(
                f"Cannot reach DocuMind backend at {self.base_url}: {exc}",
                error_code="backend_unreachable",
            ) from exc

    def compare_documents(
        self,
        *,
        document_ids: list[str],
        dimensions: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"document_ids": document_ids}
        if dimensions:
            payload["dimensions"] = dimensions
        return dict(
            self._request(
                "POST",
                "/api/v1/research/compare",
                timeout_override=self._research_timeout,
                json=payload,
            )
        )

    def ask_chat(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"question": question, "top_k": top_k}
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if collection_id:
            payload["collection_id"] = collection_id
        if document_ids:
            payload["document_ids"] = document_ids
        return dict(
            self._request(
                "POST",
                "/api/v1/chat",
                timeout_override=max(self._timeout, 120.0),
                json=payload,
            )
        )

    def list_conversations(self) -> list[dict[str, Any]]:
        return list(self._request("GET", "/api/v1/conversations"))

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        return dict(self._request("GET", f"/api/v1/conversations/{conversation_id}"))

    def clear_conversation_messages(self, conversation_id: str) -> dict[str, Any]:
        return dict(self._request("DELETE", f"/api/v1/conversations/{conversation_id}/messages"))

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/api/v1/conversations/{conversation_id}")
