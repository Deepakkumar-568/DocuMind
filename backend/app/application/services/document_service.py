"""Document & collection orchestration service (upload, ingestion, retry, deletion)."""

from __future__ import annotations

from uuid import uuid4

from app.ai_engine.chunking.tokenizer_chunker import (
    ChunkingConfig,
    TextTokenizer,
    TokenizerAwareChunker,
)
from app.ai_engine.extraction.base import ExtractionError
from app.ai_engine.extraction.factory import get_extractor
from app.application.services.validation import validate_upload
from app.core.logging import get_logger
from app.domain.entities.document import (
    Chunk,
    Collection,
    Document,
    ProcessingStatus,
)
from app.domain.exceptions import (
    DomainError,
    DuplicateEntityError,
    EntityNotFoundError,
)
from app.domain.interfaces.embedding import EmbeddingProvider
from app.domain.interfaces.repositories import (
    ChunkRepository,
    CollectionRepository,
    DocumentRepository,
)
from app.domain.interfaces.storage import FileStorage
from app.domain.interfaces.vector_store import VectorRecord, VectorStoreRepository

logger = get_logger(__name__)


class DocumentService:
    """Coordinates collections, file storage, extraction, chunking, and cleanup."""

    def __init__(
        self,
        *,
        collection_repo: CollectionRepository,
        document_repo: DocumentRepository,
        chunk_repo: ChunkRepository,
        storage: FileStorage,
        tokenizer: TextTokenizer,
        chunking_config: ChunkingConfig,
        max_upload_size_bytes: int,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStoreRepository | None = None,
    ) -> None:
        self._collections = collection_repo
        self._documents = document_repo
        self._chunks = chunk_repo
        self._storage = storage
        self._chunker = TokenizerAwareChunker(tokenizer=tokenizer, config=chunking_config)
        self._max_upload_size_bytes = max_upload_size_bytes
        self._embeddings = embedding_provider
        self._vector_store = vector_store

    # ------------------------------------------------------------------
    # Collections
    # ------------------------------------------------------------------

    def create_collection(self, name: str, description: str | None = None) -> Collection:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise DomainError("Collection name cannot be blank.")
        if self._collections.get_by_name(cleaned_name) is not None:
            raise DuplicateEntityError(f"Collection '{cleaned_name}' already exists.")
        entity = Collection(
            collection_id=uuid4().hex,
            name=cleaned_name,
            description=description.strip() if description else None,
        )
        return self._collections.create(entity)

    def list_collections(self) -> list[Collection]:
        return self._collections.list_all()

    def get_collection(self, collection_id: str) -> Collection:
        collection = self._collections.get_by_id(collection_id)
        if collection is None:
            raise EntityNotFoundError(f"Collection '{collection_id}' not found.")
        return collection

    def delete_collection(self, collection_id: str) -> None:
        self.get_collection(collection_id)
        docs = self._documents.list_documents(collection_id=collection_id)
        if self._vector_store is not None:
            self._vector_store.delete_by_collection(collection_id)
        self._collections.delete(collection_id)
        # Clean up physical files only after the DB deletion succeeds.
        for doc in docs:
            self._storage.delete(doc.storage_key)

    # ------------------------------------------------------------------
    # Documents & Ingestion
    # ------------------------------------------------------------------

    def ingest_bytes(
        self,
        *,
        collection_id: str,
        filename: str | None,
        data: bytes,
    ) -> tuple[Document, list[str]]:
        """Validate, store, extract, and chunk a single uploaded document."""
        self.get_collection(collection_id)
        safe_name, source_type, content_hash = validate_upload(
            filename,
            data,
            max_size_bytes=self._max_upload_size_bytes,
        )

        existing = self._documents.get_by_hash(collection_id, content_hash)
        if existing is not None:
            raise DuplicateEntityError(
                f"Duplicate document '{safe_name}' matches existing document "
                f"'{existing.filename}' (id={existing.document_id})."
            )

        document_id = uuid4().hex
        storage_key = f"{document_id}.{source_type.value}"
        self._storage.save(storage_key, data)

        doc = Document(
            document_id=document_id,
            collection_id=collection_id,
            filename=safe_name,
            storage_key=storage_key,
            file_type=source_type,
            content_hash=content_hash,
            size_bytes=len(data),
            processing_status=ProcessingStatus.PENDING,
        )
        try:
            doc = self._documents.create(doc)
        except Exception:
            self._storage.delete(storage_key)
            raise

        return self._process_document(doc, data)

    def reprocess_document(self, document_id: str) -> tuple[Document, list[str]]:
        """Retry extraction and chunking for an existing stored document."""
        doc = self.get_document(document_id)
        data = self._storage.read(doc.storage_key)
        return self._process_document(doc, data)

    def _process_document(self, doc: Document, data: bytes) -> tuple[Document, list[str]]:
        self._documents.update_status(
            doc.document_id,
            ProcessingStatus.PROCESSING,
            error_message=None,
        )
        warnings: list[str] = []
        try:
            extractor = get_extractor(doc.file_type)
            result = extractor.extract(
                data,
                document_id=doc.document_id,
                document_name=doc.filename,
            )
            warnings.extend(result.warnings)

            chunks = self._chunker.chunk_units(
                result.units,
                collection_id=doc.collection_id,
            )
            if not chunks:
                raise ExtractionError("Document produced zero non-empty chunks after processing.")

            # When embeddings + vector store are wired, generate and index vectors
            # before finalizing DB state. Roll back vectors if persistence fails.
            indexed_vectors = False
            if self._embeddings is not None and self._vector_store is not None:
                texts = [chunk.text for chunk in chunks]
                embeddings = self._embeddings.embed_documents(texts)
                if len(embeddings) != len(chunks):
                    raise RuntimeError(
                        f"Embedding count mismatch: got {len(embeddings)} for {len(chunks)} chunks."
                    )
                vector_records = [
                    VectorRecord(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        collection_id=chunk.collection_id,
                        text=chunk.text,
                        embedding=vec,
                        embedding_model=self._embeddings.model_name,
                        metadata=chunk.to_source_location(),
                    )
                    for chunk, vec in zip(chunks, embeddings, strict=True)
                ]
                # Remove stale vectors from any previous run before writing fresh ones.
                self._vector_store.delete_by_document(doc.document_id)
                self._vector_store.upsert(vector_records)
                indexed_vectors = True

            try:
                chunk_count = self._chunks.replace_for_document(doc.document_id, chunks)
                updated = self._documents.update_status(
                    doc.document_id,
                    ProcessingStatus.COMPLETED,
                    page_count=result.page_count,
                    chunk_count=chunk_count,
                    error_message=None,
                )
            except Exception:
                if indexed_vectors and self._vector_store is not None:
                    self._vector_store.delete_by_document(doc.document_id)
                raise

            assert updated is not None
            logger.info(
                "Ingested document %s (%s): %d chunks (vectors_indexed=%s)",
                updated.document_id,
                updated.filename,
                chunk_count,
                indexed_vectors,
            )
            return updated, warnings
        except Exception as exc:
            error_msg = str(exc)
            logger.warning(
                "Failed to ingest document %s (%s): %s",
                doc.document_id,
                doc.filename,
                error_msg,
            )
            if self._vector_store is not None:
                try:
                    self._vector_store.delete_by_document(doc.document_id)
                except Exception as cleanup_exc:
                    logger.warning(
                        "Failed to clean partial vectors for '%s': %s",
                        doc.document_id,
                        cleanup_exc,
                    )
            updated = self._documents.update_status(
                doc.document_id,
                ProcessingStatus.FAILED,
                chunk_count=0,
                error_message=error_msg,
            )
            assert updated is not None
            return updated, warnings

    def get_document(self, document_id: str) -> Document:
        doc = self._documents.get_by_id(document_id)
        if doc is None:
            raise EntityNotFoundError(f"Document '{document_id}' not found.")
        return doc

    def list_documents(
        self,
        *,
        collection_id: str | None = None,
        status: ProcessingStatus | None = None,
    ) -> list[Document]:
        return self._documents.list_documents(
            collection_id=collection_id,
            status=status,
        )

    def list_chunks(self, document_id: str) -> list[Chunk]:
        self.get_document(document_id)
        return self._chunks.list_by_document(document_id)

    def delete_document(self, document_id: str) -> None:
        doc = self.get_document(document_id)
        if self._vector_store is not None:
            self._vector_store.delete_by_document(document_id)
        # Cascade deletes chunk rows in DB via ON DELETE CASCADE.
        self._documents.delete(document_id)
        self._storage.delete(doc.storage_key)
