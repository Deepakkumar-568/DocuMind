"""Pure Python domain entities representing DocuMind's document lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class SourceType(str, Enum):
    """Supported document source formats."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class ProcessingStatus(str, Enum):
    """Ingestion lifecycle states for an uploaded document."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class Collection:
    """Logical grouping of documents (e.g., 'Transformer Papers')."""

    collection_id: str
    name: str
    description: str | None = None
    created_at: datetime | None = None


@dataclass(frozen=True)
class Document:
    """Uploaded document metadata and ingestion status."""

    document_id: str
    collection_id: str
    filename: str
    storage_key: str
    file_type: SourceType
    content_hash: str
    size_bytes: int
    processing_status: ProcessingStatus = ProcessingStatus.PENDING
    page_count: int | None = None
    chunk_count: int = 0
    error_message: str | None = None
    upload_timestamp: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True)
class ExtractedUnit:
    """Standardized unit of extracted text preserving original document location.

    Source-specific location rules:
    - PDF:  `page_number` populated (1-indexed); `line_range` is None.
    - DOCX: `page_number` MUST remain None; `paragraph_index` (1-indexed) and
            optional `section_heading` populated.
    - TXT:  `page_number` MUST remain None; `paragraph_index` and/or
            `line_range` ([start_line, end_line], 1-indexed inclusive) populated.
    """

    document_id: str
    document_name: str
    source_type: SourceType
    text: str
    extraction_method: str
    page_number: int | None = None
    paragraph_index: int | None = None
    line_range: tuple[int, int] | None = None
    section_heading: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    """A tokenizer-bounded text chunk ready for embedding and citation mapping."""

    chunk_id: str
    document_id: str
    collection_id: str
    chunk_index: int
    text: str
    token_count: int
    total_token_count: int
    source_type: SourceType
    document_name: str
    extraction_method: str
    page_number: int | None = None
    paragraph_index: int | None = None
    line_range: tuple[int, int] | None = None
    section_heading: str | None = None

    def to_source_location(self) -> dict[str, Any]:
        """Serialize source-specific location metadata without inventing missing fields."""
        location: dict[str, Any] = {
            "source_type": self.source_type.value,
            "document_name": self.document_name,
            "extraction_method": self.extraction_method,
        }
        if self.section_heading:
            location["section_heading"] = self.section_heading
        if self.source_type == SourceType.PDF and self.page_number is not None:
            location["page_number"] = self.page_number
        if self.source_type in (SourceType.DOCX, SourceType.TXT):
            if self.paragraph_index is not None:
                location["paragraph_index"] = self.paragraph_index
        if self.source_type == SourceType.TXT and self.line_range is not None:
            location["line_range"] = [self.line_range[0], self.line_range[1]]
        return location
