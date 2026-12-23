"""Standardized extractor interface and extraction result schema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.domain.entities.document import ExtractedUnit, SourceType


class ExtractionError(Exception):
    """Raised when a document cannot be decoded or extracted safely."""


@dataclass(frozen=True)
class ExtractionResult:
    """Output returned by every document extractor."""

    units: list[ExtractedUnit]
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)


class DocumentExtractor(ABC):
    """Common interface implemented by PDF, DOCX, and TXT extractors."""

    source_type: SourceType

    @abstractmethod
    def extract(
        self,
        data: bytes,
        *,
        document_id: str,
        document_name: str,
    ) -> ExtractionResult:
        """Extract structured text units from raw file bytes."""
