"""Collection management REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_document_service
from app.application.schemas.documents import CollectionCreate, CollectionResponse
from app.application.services.document_service import DocumentService

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post(
    "",
    response_model=CollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a document collection",
)
def create_collection(
    payload: CollectionCreate,
    service: DocumentService = Depends(get_document_service),
) -> CollectionResponse:
    collection = service.create_collection(name=payload.name, description=payload.description)
    return CollectionResponse.from_entity(collection)


@router.get(
    "",
    response_model=list[CollectionResponse],
    summary="List all document collections",
)
def list_collections(
    service: DocumentService = Depends(get_document_service),
) -> list[CollectionResponse]:
    return [CollectionResponse.from_entity(c) for c in service.list_collections()]


@router.get(
    "/{collection_id}",
    response_model=CollectionResponse,
    summary="Get a collection by ID",
)
def get_collection(
    collection_id: str,
    service: DocumentService = Depends(get_document_service),
) -> CollectionResponse:
    return CollectionResponse.from_entity(service.get_collection(collection_id))


@router.delete(
    "/{collection_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a collection and all associated documents/chunks",
)
def delete_collection(
    collection_id: str,
    service: DocumentService = Depends(get_document_service),
) -> Response:
    service.delete_collection(collection_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
