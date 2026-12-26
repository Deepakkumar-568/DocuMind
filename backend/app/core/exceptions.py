"""Application-level exceptions and FastAPI exception handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import get_logger, request_id_ctx
from app.domain.exceptions import (
    DomainError,
    DuplicateEntityError,
    EntityNotFoundError,
    InvalidStateTransitionError,
)

logger = get_logger(__name__)


class DocuMindError(Exception):
    """Base application exception carrying an HTTP status code and error code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class ConfigurationError(DocuMindError):
    """Raised when required configuration is missing or invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="configuration_error",
        )


class ServiceUnavailableError(DocuMindError):
    """Raised when a dependent service (DB, Qdrant, Ollama) cannot be reached."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="service_unavailable",
        )


def _error_payload(error_code: str, message: str, details: object | None = None) -> dict:
    payload: dict[str, object] = {
        "error": {
            "code": error_code,
            "message": message,
            "request_id": request_id_ctx.get(),
        }
    }
    if details is not None:
        payload["error"]["details"] = details  # type: ignore[index]
    return payload


def register_exception_handlers(app: FastAPI) -> None:
    """Register consistent JSON error handlers on the FastAPI app."""

    @app.exception_handler(DocuMindError)
    async def handle_app_error(_request: Request, exc: DocuMindError) -> JSONResponse:
        logger.warning("Application error [%s]: %s", exc.error_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error_code, exc.message),
        )

    @app.exception_handler(DomainError)
    async def handle_domain_error(_request: Request, exc: DomainError) -> JSONResponse:
        if isinstance(exc, EntityNotFoundError):
            http_status, code = status.HTTP_404_NOT_FOUND, "not_found"
        elif isinstance(exc, DuplicateEntityError):
            http_status, code = status.HTTP_409_CONFLICT, "duplicate_entity"
        elif isinstance(exc, InvalidStateTransitionError):
            http_status, code = status.HTTP_409_CONFLICT, "invalid_state_transition"
        else:
            http_status, code = status.HTTP_400_BAD_REQUEST, "domain_error"
        logger.warning("Domain error [%s]: %s", code, str(exc))
        return JSONResponse(
            status_code=http_status,
            content=_error_payload(code, str(exc)),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                "validation_error",
                "Request validation failed.",
                details=exc.errors(),
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "internal_error",
                "An unexpected internal error occurred.",
            ),
        )
