"""Unit tests for file validation, hashing, and safe local file storage."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.application.services.validation import sanitize_filename, validate_upload
from app.core.exceptions import DocuMindError
from app.domain.entities.document import SourceType
from app.infrastructure.storage.local_storage import LocalFileStorage


def test_sanitize_filename_strips_traversal_and_unsafe_chars() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("my research paper (v1)!.pdf") == "my research paper _v1_.pdf"


def test_validate_upload_rejects_spoofed_and_unsupported_files() -> None:
    with pytest.raises(DocuMindError, match="Unsupported file extension"):
        validate_upload("script.exe", b"MZ...", max_size_bytes=1024)

    with pytest.raises(DocuMindError, match="valid PDF header"):
        validate_upload("fake.pdf", b"plain text pretending to be pdf", max_size_bytes=1024)

    with pytest.raises(DocuMindError, match="valid ZIP/OOXML"):
        validate_upload("fake.docx", b"not a zip archive", max_size_bytes=1024)

    with pytest.raises(DocuMindError, match="binary NUL"):
        validate_upload("bad.txt", b"hello\x00world", max_size_bytes=1024)

    with pytest.raises(DocuMindError, match="empty"):
        validate_upload("empty.txt", b"", max_size_bytes=1024)

    with pytest.raises(DocuMindError, match="maximum allowed size"):
        validate_upload("big.txt", b"a" * 2048, max_size_bytes=1024)


def test_validate_upload_accepts_valid_txt_and_returns_sha256() -> None:
    safe_name, source_type, digest = validate_upload(
        "notes.txt",
        b"DocuMind test content.",
        max_size_bytes=1024,
    )
    assert safe_name == "notes.txt"
    assert source_type == SourceType.TXT
    assert len(digest) == 64


def test_local_storage_blocks_path_traversal(tmp_path: Path) -> None:
    storage = LocalFileStorage(tmp_path / "uploads")
    with pytest.raises(DocuMindError, match="Invalid storage key"):
        storage.save("../escape.txt", b"nope")
    with pytest.raises(DocuMindError, match="Invalid storage key"):
        storage.save("sub/file.txt", b"nope")

    storage.save("abc123.txt", b"hello")
    assert storage.exists("abc123.txt")
    assert storage.read("abc123.txt") == b"hello"
    assert storage.delete("abc123.txt") is True
    assert storage.exists("abc123.txt") is False
