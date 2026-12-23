"""Request and response schemas for collections, documents, and chunks."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.domain.entities.document import (
    Chunk,
    Collection,
    Document,
    ProcessingStatus,
    SourceType,
)


class CollectionCreate(BaseModel):
    """Payload to create a new document collection."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)


class CollectionResponse(BaseModel):
    """Public representation of a collection."""

    collection_id: str
    name: str
    description: str | None = None
    created_at: datetime | None = None

    @classmethod
    def from_entity(cls, entity: Collection) -> "CollectionResponse":
        return cls(
            collection_id=entity.collection_id,
            name=entity.name,
            description=entity.description,
            created_at=entity.created_at,
        )


class DocumentResponse(BaseModel):
    """Public document metadata (never exposes internal storage keys or paths)."""

    document_id: str
    collection_id: str
    filename: str
    file_type: SourceType
    content_hash: str
    size_bytes: int
    processing_status: ProcessingStatus
    page_count: int | None = None
    chunk_count: int = 0
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)
    upload_timestamp: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def from_entity(
        cls,
        entity: Document,
        *,
        warnings: list[str] | None = None,
    ) -> "DocumentResponse":
        return cls(
            document_id=entity.document_id,
            collection_id=entity.collection_id,
            filename=entity.filename,
            file_type=entity.file_type,
            content_hash=entity.content_hash,
            size_bytes=entity.size_bytes,
            processing_status=entity.processing_status,
            page_count=entity.page_count,
            chunk_count=entity.chunk_count,
            error_message=entity.error_message,
            warnings=warnings or [],
            upload_timestamp=entity.upload_timestamp,
            updated_at=entity.updated_at,
        )


class UploadItemResult(BaseModel):
    """Per-file outcome inside a multi-document upload response."""

    filename: str
    status: str
    document: DocumentResponse | None = None
    error: str | None = None
    error_code: str | None = None


class MultiUploadResponse(BaseModel):
    """Aggregated response for single or multi-document uploads."""

    uploaded_count: int
    failed_count: int
    results: list[UploadItemResult]


class ChunkResponse(BaseModel):
    """Public chunk metadata and text returned for inspection or citations."""

    chunk_id: str
    document_id: str
    collection_id: str
    chunk_index: int
    text: str
    token_count: int
    total_token_count: int
    source_location: dict[str, Any]

    @classmethod
    def from_entity(cls, entity: Chunk) -> "ChunkResponse":
        return cls(
            chunk_id=entity.chunk_id,
            document_id=entity.document_id,
            collection_id=entity.collection_id,
            chunk_index=entity.chunk_index,
            text=entity.text,
            token_count=entity.token_count,
            total_token_count=entity.total_token_count,
            source_location=entity.to_source_location(),
        )
