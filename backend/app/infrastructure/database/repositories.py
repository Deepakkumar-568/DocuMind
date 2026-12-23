"""SQLAlchemy implementations of collection, document, and chunk repositories."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.domain.entities.conversation import Conversation, EvidenceStatus, Message, MessageRole
from app.domain.entities.document import (
    Chunk,
    Collection,
    Document,
    ProcessingStatus,
    SourceType,
)
from app.domain.interfaces.repositories import (
    ChunkRepository,
    CollectionRepository,
    ConversationRepository,
    DocumentRepository,
)
from app.infrastructure.database.models import (
    ChunkORM,
    CollectionORM,
    ConversationORM,
    DocumentORM,
    MessageORM,
)


def _to_collection(row: CollectionORM) -> Collection:
    return Collection(
        collection_id=row.collection_id,
        name=row.name,
        description=row.description,
        created_at=row.created_at,
    )


def _to_document(row: DocumentORM) -> Document:
    return Document(
        document_id=row.document_id,
        collection_id=row.collection_id,
        filename=row.filename,
        storage_key=row.storage_key,
        file_type=SourceType(row.file_type),
        content_hash=row.content_hash,
        size_bytes=row.size_bytes,
        processing_status=ProcessingStatus(row.processing_status),
        page_count=row.page_count,
        chunk_count=row.chunk_count,
        error_message=row.error_message,
        upload_timestamp=row.upload_timestamp,
        updated_at=row.updated_at,
    )


def _to_chunk(row: ChunkORM) -> Chunk:
    loc = row.source_location or {}
    raw_line_range = loc.get("line_range")
    line_range = (
        (int(raw_line_range[0]), int(raw_line_range[1]))
        if isinstance(raw_line_range, list) and len(raw_line_range) == 2
        else None
    )
    return Chunk(
        chunk_id=row.chunk_id,
        document_id=row.document_id,
        collection_id=row.collection_id,
        chunk_index=row.chunk_index,
        text=row.text,
        token_count=row.token_count,
        total_token_count=row.total_token_count,
        source_type=SourceType(loc.get("source_type", "txt")),
        document_name=str(loc.get("document_name", "")),
        extraction_method=str(loc.get("extraction_method", "unknown")),
        page_number=loc.get("page_number"),
        paragraph_index=loc.get("paragraph_index"),
        line_range=line_range,
        section_heading=row.section_heading or loc.get("section_heading"),
    )


class SQLAlchemyCollectionRepository(CollectionRepository):
    """SQLAlchemy-backed repository for collections."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, collection: Collection) -> Collection:
        row = CollectionORM(
            collection_id=collection.collection_id,
            name=collection.name,
            description=collection.description,
        )
        self._session.add(row)
        self._session.commit()
        self._session.refresh(row)
        return _to_collection(row)

    def get_by_id(self, collection_id: str) -> Collection | None:
        row = self._session.get(CollectionORM, collection_id)
        return _to_collection(row) if row else None

    def get_by_name(self, name: str) -> Collection | None:
        stmt = select(CollectionORM).where(CollectionORM.name == name)
        row = self._session.scalars(stmt).first()
        return _to_collection(row) if row else None

    def list_all(self) -> list[Collection]:
        stmt = select(CollectionORM).order_by(CollectionORM.created_at.desc())
        return [_to_collection(r) for r in self._session.scalars(stmt).all()]

    def delete(self, collection_id: str) -> bool:
        row = self._session.get(CollectionORM, collection_id)
        if not row:
            return False
        self._session.delete(row)
        self._session.commit()
        return True


class SQLAlchemyDocumentRepository(DocumentRepository):
    """SQLAlchemy-backed repository for documents."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, document: Document) -> Document:
        row = DocumentORM(
            document_id=document.document_id,
            collection_id=document.collection_id,
            filename=document.filename,
            storage_key=document.storage_key,
            file_type=document.file_type.value,
            content_hash=document.content_hash,
            size_bytes=document.size_bytes,
            processing_status=document.processing_status.value,
            page_count=document.page_count,
            chunk_count=document.chunk_count,
            error_message=document.error_message,
        )
        self._session.add(row)
        self._session.commit()
        self._session.refresh(row)
        return _to_document(row)

    def get_by_id(self, document_id: str) -> Document | None:
        row = self._session.get(DocumentORM, document_id)
        return _to_document(row) if row else None

    def get_by_hash(self, collection_id: str, content_hash: str) -> Document | None:
        stmt = select(DocumentORM).where(
            DocumentORM.collection_id == collection_id,
            DocumentORM.content_hash == content_hash,
        )
        row = self._session.scalars(stmt).first()
        return _to_document(row) if row else None

    def list_documents(
        self,
        *,
        collection_id: str | None = None,
        status: ProcessingStatus | None = None,
    ) -> list[Document]:
        stmt = select(DocumentORM)
        if collection_id is not None:
            stmt = stmt.where(DocumentORM.collection_id == collection_id)
        if status is not None:
            stmt = stmt.where(DocumentORM.processing_status == status.value)
        stmt = stmt.order_by(DocumentORM.upload_timestamp.desc())
        return [_to_document(r) for r in self._session.scalars(stmt).all()]

    def update_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        *,
        page_count: int | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> Document | None:
        row = self._session.get(DocumentORM, document_id)
        if not row:
            return None
        row.processing_status = status.value
        row.updated_at = datetime.now(timezone.utc)
        if page_count is not None:
            row.page_count = page_count
        if chunk_count is not None:
            row.chunk_count = chunk_count
        row.error_message = error_message
        self._session.commit()
        self._session.refresh(row)
        return _to_document(row)

    def delete(self, document_id: str) -> bool:
        row = self._session.get(DocumentORM, document_id)
        if not row:
            return False
        self._session.delete(row)
        self._session.commit()
        return True


class SQLAlchemyChunkRepository(ChunkRepository):
    """SQLAlchemy-backed repository for chunk records."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def replace_for_document(self, document_id: str, chunks: list[Chunk]) -> int:
        self._session.execute(
            delete(ChunkORM).where(ChunkORM.document_id == document_id)
        )
        orm_rows = [
            ChunkORM(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                collection_id=chunk.collection_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                token_count=chunk.token_count,
                total_token_count=chunk.total_token_count,
                section_heading=chunk.section_heading,
                source_location=chunk.to_source_location(),
            )
            for chunk in chunks
        ]
        if orm_rows:
            self._session.add_all(orm_rows)
        self._session.commit()
        return len(orm_rows)

    def list_by_document(self, document_id: str) -> list[Chunk]:
        stmt = (
            select(ChunkORM)
            .where(ChunkORM.document_id == document_id)
            .order_by(ChunkORM.chunk_index.asc())
        )
        return [_to_chunk(r) for r in self._session.scalars(stmt).all()]

    def list_filtered(
        self,
        *,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[Chunk]:
        stmt = select(ChunkORM)
        if collection_id is not None:
            stmt = stmt.where(ChunkORM.collection_id == collection_id)
        if document_ids:
            stmt = stmt.where(ChunkORM.document_id.in_(document_ids))
        stmt = stmt.order_by(ChunkORM.document_id.asc(), ChunkORM.chunk_index.asc())
        return [_to_chunk(r) for r in self._session.scalars(stmt).all()]

    def delete_by_document(self, document_id: str) -> int:
        result = self._session.execute(
            delete(ChunkORM).where(ChunkORM.document_id == document_id)
        )
        self._session.commit()
        return int(result.rowcount or 0)


def _to_conversation(row: ConversationORM) -> Conversation:
    return Conversation(
        conversation_id=row.conversation_id,
        title=row.title,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_message(row: MessageORM) -> Message:
    return Message(
        message_id=row.message_id,
        conversation_id=row.conversation_id,
        role=MessageRole(row.role),
        content=row.content,
        citations=list(row.citations or []),
        evidence_status=EvidenceStatus(row.evidence_status) if row.evidence_status else None,
        model_name=row.model_name,
        safety_flagged=bool(row.safety_flagged),
        safety_reasons=list(row.safety_reasons or []),
        created_at=row.created_at,
    )


class SQLAlchemyConversationRepository(ConversationRepository):
    """SQLAlchemy-backed repository for conversations and messages."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_conversation(self, conversation: Conversation) -> Conversation:
        row = ConversationORM(
            conversation_id=conversation.conversation_id,
            title=conversation.title,
        )
        self._session.add(row)
        self._session.commit()
        self._session.refresh(row)
        return _to_conversation(row)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        row = self._session.get(ConversationORM, conversation_id)
        return _to_conversation(row) if row else None

    def list_conversations(self) -> list[Conversation]:
        stmt = select(ConversationORM).order_by(ConversationORM.updated_at.desc())
        return [_to_conversation(r) for r in self._session.scalars(stmt).all()]

    def add_message(self, message: Message) -> Message:
        row = MessageORM(
            message_id=message.message_id,
            conversation_id=message.conversation_id,
            role=message.role.value,
            content=message.content,
            citations=message.citations,
            evidence_status=message.evidence_status.value if message.evidence_status else None,
            model_name=message.model_name,
            safety_flagged=message.safety_flagged,
            safety_reasons=list(message.safety_reasons),
        )
        self._session.add(row)
        conv = self._session.get(ConversationORM, message.conversation_id)
        if conv is not None:
            conv.updated_at = datetime.now(timezone.utc)
        self._session.commit()
        self._session.refresh(row)
        return _to_message(row)

    def list_messages(self, conversation_id: str) -> list[Message]:
        stmt = (
            select(MessageORM)
            .where(MessageORM.conversation_id == conversation_id)
            .order_by(MessageORM.created_at.asc(), MessageORM.message_id.asc())
        )
        return [_to_message(r) for r in self._session.scalars(stmt).all()]

    def clear_messages(self, conversation_id: str) -> int:
        result = self._session.execute(
            delete(MessageORM).where(MessageORM.conversation_id == conversation_id)
        )
        self._session.commit()
        return int(result.rowcount or 0)

    def delete_conversation(self, conversation_id: str) -> bool:
        row = self._session.get(ConversationORM, conversation_id)
        if not row:
            return False
        self._session.delete(row)
        self._session.commit()
        return True
