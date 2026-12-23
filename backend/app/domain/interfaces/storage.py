"""Abstract file storage contract keeping filesystem details out of services."""

from __future__ import annotations

from abc import ABC, abstractmethod


class FileStorage(ABC):
    """Stores and retrieves raw uploaded document bytes by opaque storage key."""

    @abstractmethod
    def save(self, storage_key: str, data: bytes) -> None:
        """Persist raw bytes under `storage_key`."""

    @abstractmethod
    def read(self, storage_key: str) -> bytes:
        """Read raw bytes stored under `storage_key`."""

    @abstractmethod
    def delete(self, storage_key: str) -> bool:
        """Delete stored bytes if present. Returns True if a file was removed."""

    @abstractmethod
    def exists(self, storage_key: str) -> bool:
        """Return True if `storage_key` exists in storage."""
