"""Safe local filesystem adapter implementing FileStorage."""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import DocuMindError
from app.domain.interfaces.storage import FileStorage


class LocalFileStorage(FileStorage):
    """Stores uploaded documents safely inside a single root directory.

    Defends against path traversal by resolving every target path and verifying
    it stays strictly inside `base_dir`.
    """

    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = Path(base_dir).resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, storage_key: str) -> Path:
        if not storage_key or "/" in storage_key or "\\" in storage_key or ".." in storage_key:
            raise DocuMindError(
                "Invalid storage key.",
                status_code=400,
                error_code="invalid_storage_key",
            )
        target = (self._base_dir / storage_key).resolve()
        if target.parent != self._base_dir:
            raise DocuMindError(
                "Resolved storage path escapes storage root.",
                status_code=400,
                error_code="invalid_storage_key",
            )
        return target

    def save(self, storage_key: str, data: bytes) -> None:
        target = self._resolve_safe_path(storage_key)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_bytes(data)
        tmp_path.replace(target)

    def read(self, storage_key: str) -> bytes:
        target = self._resolve_safe_path(storage_key)
        if not target.exists():
            raise FileNotFoundError(f"Stored file missing for key '{storage_key}'.")
        return target.read_bytes()

    def delete(self, storage_key: str) -> bool:
        target = self._resolve_safe_path(storage_key)
        if not target.exists():
            return False
        target.unlink()
        return True

    def exists(self, storage_key: str) -> bool:
        target = self._resolve_safe_path(storage_key)
        return target.exists()
