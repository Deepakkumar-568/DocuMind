"""Upload validation: filename sanitization, extension/content checks, and hashing."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path

from fastapi import status

from app.core.exceptions import DocuMindError
from app.domain.entities.document import SourceType

_ALLOWED_EXTENSIONS: dict[str, SourceType] = {
    ".pdf": SourceType.PDF,
    ".docx": SourceType.DOCX,
    ".txt": SourceType.TXT,
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def sanitize_filename(raw_name: str | None) -> str:
    """Strip directory components and unsafe characters while keeping readability."""
    base = Path(raw_name or "document").name.strip()
    cleaned = _SAFE_NAME_RE.sub("_", base).strip(". ")
    if not cleaned:
        return "document"
    return cleaned[:200]


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for duplicate ingestion prevention."""
    return hashlib.sha256(data).hexdigest()


def _validate_pdf_bytes(data: bytes) -> None:
    if not data.lstrip().startswith(b"%PDF-"):
        raise DocuMindError(
            "File extension is .pdf, but content does not start with a valid PDF header.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_file_content",
        )


def _validate_docx_bytes(data: bytes) -> None:
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise DocuMindError(
            "File extension is .docx, but content is not a valid ZIP/OOXML archive.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_file_content",
        )
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile as exc:
        raise DocuMindError(
            "Corrupt DOCX archive.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_file_content",
        ) from exc
    if "word/document.xml" not in names:
        raise DocuMindError(
            "ZIP archive is missing required DOCX entry 'word/document.xml'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_file_content",
        )


def _validate_txt_bytes(data: bytes) -> None:
    if b"\x00" in data:
        raise DocuMindError(
            "File extension is .txt, but content contains binary NUL bytes.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_file_content",
        )
    if not data.strip():
        raise DocuMindError(
            "Uploaded TXT file is empty or contains only whitespace.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="empty_file",
        )


def validate_upload(
    filename: str | None,
    data: bytes,
    *,
    max_size_bytes: int,
) -> tuple[str, SourceType, str]:
    """Validate uploaded filename, size, extension, and actual content bytes.

    Returns:
        `(safe_filename, source_type, content_hash)`
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    source_type = _ALLOWED_EXTENSIONS.get(ext)
    if source_type is None:
        allowed = ", ".join(sorted(_ALLOWED_EXTENSIONS))
        raise DocuMindError(
            f"Unsupported file extension '{ext or '(none)'}'. Allowed: {allowed}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="unsupported_file_type",
        )

    if not data:
        raise DocuMindError(
            "Uploaded file is empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="empty_file",
        )

    if len(data) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise DocuMindError(
            f"File exceeds maximum allowed size of {limit_mb:.1f} MB.",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="file_too_large",
        )

    if source_type == SourceType.PDF:
        _validate_pdf_bytes(data)
    elif source_type == SourceType.DOCX:
        _validate_docx_bytes(data)
    elif source_type == SourceType.TXT:
        _validate_txt_bytes(data)

    return safe_name, source_type, compute_sha256(data)
