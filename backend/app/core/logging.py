"""Structured logging setup with request-ID correlation support."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# Tracks the active HTTP request ID across async/sync log records in the same request.
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    """Attach the current request_id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        return True


class JsonLogFormatter(logging.Formatter):
    """Minimal JSON formatter suitable for structured log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class TextLogFormatter(logging.Formatter):
    """Human-readable structured console formatter for local development."""

    DEFAULT_FORMAT = (
        "%(asctime)s | %(levelname)-8s | req=%(request_id)s | %(name)s | %(message)s"
    )

    def __init__(self) -> None:
        super().__init__(fmt=self.DEFAULT_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")


def configure_logging(log_level: str = "INFO", log_format: str = "text") -> None:
    """Configure root logging once without duplicating handlers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level.upper())

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter() if log_format == "json" else TextLogFormatter())
    handler.addFilter(RequestIdFilter())

    # Replace existing handlers so repeated app factory calls (e.g., tests) stay clean.
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Reduce noise from verbose HTTP server access logs when needed.
    logging.getLogger("uvicorn.access").setLevel(log_level.upper())


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
