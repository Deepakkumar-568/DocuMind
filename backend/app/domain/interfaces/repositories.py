"""Abstract relational repository contracts for collections, documents, and chunks."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.domain.entities.conversation import Conversation, Message
from app.domain.entities.document import (
    Chunk,
    Collection,
    Document,
    ProcessingStatus,
)


class CollectionRepository(ABC):
    """Persistence contract for document collections."""

    @abstractmethod
    def create(self, collection: Collection) -> Collection:
        """Persist a new collection."""

    @abstractmethod
    def get_by_id(self, collection_id: str) -> Collection | None:
        """Fetch a collection by ID."""

    @abstractmethod
    def get_by_name(self, name: str) -> Collection | None:
        """Fetch a collection by unique name."""

    @abstractmethod
    def list_all(self) -> list[Collection]:
        """Return all collections ordered by creation time."""

    @abstractmethod
    def delete(self, collection_id: str) -> bool:
        """Delete a collection and cascade-delete its documents/chunks."""


class DocumentRepository(ABC):
    """Persistence contract for document metadata and processing state."""

    @abstractmethod
    def create(self, document: Document) -> Document:
        """Persist a new document record."""

    @abstractmethod
    def get_by_id(self, document_id: str) -> Document | None:
        """Fetch a document by ID."""

    @abstractmethod
    def get_by_hash(self, collection_id: str, content_hash: str) -> Document | None:
        """Find an existing document with the same SHA-256 hash inside a collection."""

    @abstractmethod
    def list_documents(
        self,
        *,
        collection_id: str | None = None,
        status: ProcessingStatus | None = None,
    ) -> list[Document]:
        """List documents with optional collection and status filters."""

    @abstractmethod
    def update_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        *,
        page_count: int | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> Document | None:
        """Update document processing state and optional metadata."""

    @abstractmethod
    def delete(self, document_id: str) -> bool:
        """Delete a document record (and cascade-delete its chunks)."""


class ChunkRepository(ABC):
    """Persistence contract for document chunk metadata records."""

    @abstractmethod
    def replace_for_document(self, document_id: str, chunks: list[Chunk]) -> int:
        """Atomically replace all chunks belonging to a document."""

    @abstractmethod
    def list_by_document(self, document_id: str) -> list[Chunk]:
        """List chunks belonging to a document ordered by `chunk_index`."""

    @abstractmethod
    def list_filtered(
        self,
        *,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[Chunk]:
        """List chunks optionally restricted by collection and/or document IDs."""

    @abstractmethod
    def delete_by_document(self, document_id: str) -> int:
        """Delete all chunks belonging to a document. Returns deleted count."""


class ConversationRepository(ABC):
    """Persistence contract for multi-turn chat conversations and messages."""

    @abstractmethod
    def create_conversation(self, conversation: Conversation) -> Conversation:
        """Create a new conversation thread."""

    @abstractmethod
    def get_conversation(self, conversation_id: str) -> Conversation | None:
        """Fetch a conversation by ID."""

    @abstractmethod
    def list_conversations(self) -> list[Conversation]:
        """List all conversations ordered by most recently updated."""

    @abstractmethod
    def add_message(self, message: Message) -> Message:
        """Persist a chat message and touch parent conversation updated_at."""

    @abstractmethod
    def list_messages(self, conversation_id: str) -> list[Message]:
        """List messages for a conversation ordered chronologically."""

    @abstractmethod
    def clear_messages(self, conversation_id: str) -> int:
        """Delete all messages in a conversation while keeping the conversation."""

    @abstractmethod
    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and cascade-delete all of its messages."""
