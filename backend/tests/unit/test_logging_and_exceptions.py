"""Unit tests for structured logging and domain/app exception handling."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.core.logging import JsonLogFormatter, request_id_ctx
from app.domain.exceptions import DuplicateEntityError, EntityNotFoundError
from app.main import create_app


def test_json_log_formatter_includes_request_id() -> None:
    formatter = JsonLogFormatter()
    token = request_id_ctx.set("req-123")
    try:
        record = logging.LogRecord(
            name="documind.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello %s",
            args=("world",),
            exc_info=None,
        )
        record.request_id = request_id_ctx.get()
        parsed = json.loads(formatter.format(record))
        assert parsed["level"] == "INFO"
        assert parsed["request_id"] == "req-123"
        assert parsed["message"] == "hello world"
    finally:
        request_id_ctx.reset(token)


def test_exception_handlers_return_structured_json(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    router = APIRouter()

    @router.get("/_test/not-found")
    def raise_not_found() -> None:
        raise EntityNotFoundError("Document missing")

    @router.get("/_test/duplicate")
    def raise_duplicate() -> None:
        raise DuplicateEntityError("Document already exists")

    @router.get("/_test/unavailable")
    def raise_unavailable() -> None:
        raise ServiceUnavailableError("Vector store unreachable")

    app.include_router(router)

    with TestClient(app) as client:
        r1 = client.get("/_test/not-found")
        assert r1.status_code == 404
        assert r1.json()["error"]["code"] == "not_found"
        assert r1.json()["error"]["request_id"] == r1.headers["X-Request-ID"]

        r2 = client.get("/_test/duplicate")
        assert r2.status_code == 409
        assert r2.json()["error"]["code"] == "duplicate_entity"

        r3 = client.get("/_test/unavailable")
        assert r3.status_code == 503
        assert r3.json()["error"]["code"] == "service_unavailable"
