"""Document upload, listing, inspection, reprocessing, and deletion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile, status

from app.api.dependencies import get_app_settings, get_document_service
from app.application.schemas.documents import (
    ChunkResponse,
    DocumentResponse,
    MultiUploadResponse,
    UploadItemResult,
)
from app.application.services.document_service import DocumentService
from app.core.config import Settings
from app.core.exceptions import DocuMindError
from app.domain.entities.document import ProcessingStatus
from app.domain.exceptions import DuplicateEntityError

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload incrementally so oversized files cannot spike RAM."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            raise DocuMindError(
                f"File exceeds maximum allowed size of {limit_mb:.1f} MB.",
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                error_code="file_too_large",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post(
    "/upload",
    response_model=MultiUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and ingest one or more PDF, DOCX, or TXT documents",
)
async def upload_documents(
    collection_id: str = Form(..., description="Target collection ID"),
    files: list[UploadFile] = File(..., description="One or more PDF, DOCX, or TXT files"),
    service: DocumentService = Depends(get_document_service),
    settings: Settings = Depends(get_app_settings),
) -> MultiUploadResponse:
    # Ensure collection exists before iterating through files so a bad ID returns 404 immediately.
    service.get_collection(collection_id)

    results: list[UploadItemResult] = []
    uploaded_count = 0
    failed_count = 0

    for upload in files:
        filename = upload.filename or "unnamed"
        try:
            data = await _read_bounded_upload(upload, settings.max_upload_size_bytes)
            doc, warnings = service.ingest_bytes(
                collection_id=collection_id,
                filename=filename,
                data=data,
            )
            doc_resp = DocumentResponse.from_entity(doc, warnings=warnings)
            if doc.processing_status == ProcessingStatus.COMPLETED:
                uploaded_count += 1
                results.append(
                    UploadItemResult(filename=filename, status="completed", document=doc_resp)
                )
            else:
                failed_count += 1
                results.append(
                    UploadItemResult(
                        filename=filename,
                        status="failed",
                        document=doc_resp,
                        error=doc.error_message,
                        error_code="extraction_failed",
                    )
                )
        except DuplicateEntityError as exc:
            failed_count += 1
            results.append(
                UploadItemResult(
                    filename=filename,
                    status="failed",
                    error=str(exc),
                    error_code="duplicate_document",
                )
            )
        except DocuMindError as exc:
            failed_count += 1
            results.append(
                UploadItemResult(
                    filename=filename,
                    status="failed",
                    error=exc.message,
                    error_code=exc.error_code,
                )
            )
        finally:
            await upload.close()

    return MultiUploadResponse(
        uploaded_count=uploaded_count,
        failed_count=failed_count,
        results=results,
    )


@router.get(
    "",
    response_model=list[DocumentResponse],
    summary="List documents with optional collection and status filters",
)
def list_documents(
    collection_id: str | None = Query(default=None),
    processing_status: ProcessingStatus | None = Query(default=None, alias="status"),
    service: DocumentService = Depends(get_document_service),
) -> list[DocumentResponse]:
    docs = service.list_documents(collection_id=collection_id, status=processing_status)
    return [DocumentResponse.from_entity(d) for d in docs]


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get metadata for a single document",
)
def get_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    return DocumentResponse.from_entity(service.get_document(document_id))


@router.get(
    "/{document_id}/chunks",
    response_model=list[ChunkResponse],
    summary="List extracted chunks and source locations for a document",
)
def list_document_chunks(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> list[ChunkResponse]:
    return [ChunkResponse.from_entity(c) for c in service.list_chunks(document_id)]


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentResponse,
    summary="Retry extraction and chunking for an existing document",
)
def reprocess_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    doc, warnings = service.reprocess_document(document_id)
    return DocumentResponse.from_entity(doc, warnings=warnings)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document, its chunks, stored file, and associated vectors",
)
def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> Response:
    service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
