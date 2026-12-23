"""Request and response schemas for grounded RAG chat and conversations."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.application.schemas.retrieval import RetrievedPassageSchema
from app.domain.entities.conversation import (
    Conversation,
    EvidenceStatus,
    Message,
    MessageRole,
)


class CitationSchema(BaseModel):
    """Verified citation mapped to an actually retrieved chunk."""

    source_label: str
    chunk_id: str
    document_id: str
    document_name: str
    location_text: str
    source_location: dict[str, Any]
    score: float
    snippet: str


class ChatRequest(BaseModel):
    """Payload for asking a grounded question across documents."""

    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = None
    collection_id: str | None = None
    document_ids: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    score_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)


class ChatResponse(BaseModel):
    """Structured grounded RAG answer conforming to DocuMind generation specs."""

    conversation_id: str
    message_id: str
    answer: str
    citations: list[CitationSchema]
    retrieved_chunks: list[RetrievedPassageSchema]
    evidence_status: EvidenceStatus
    model_name: str
    invalid_citations: list[str] = Field(default_factory=list)
    safety_flagged: bool = False
    safety_reasons: list[str] = Field(default_factory=list)
    retrieval_latency_ms: float
    generation_latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatStatusResponse(BaseModel):
    """Availability status of the configured LLM inference backend."""

    ollama_base_url: str
    model_name: str
    reachable: bool


class MessageResponse(BaseModel):
    """Persisted message inside a conversation."""

    message_id: str
    conversation_id: str
    role: MessageRole
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    evidence_status: EvidenceStatus | None = None
    model_name: str | None = None
    safety_flagged: bool = False
    safety_reasons: list[str] = Field(default_factory=list)
    created_at: datetime | None = None

    @classmethod
    def from_entity(cls, msg: Message) -> "MessageResponse":
        return cls(
            message_id=msg.message_id,
            conversation_id=msg.conversation_id,
            role=msg.role,
            content=msg.content,
            citations=msg.citations,
            evidence_status=msg.evidence_status,
            model_name=msg.model_name,
            safety_flagged=msg.safety_flagged,
            safety_reasons=list(msg.safety_reasons),
            created_at=msg.created_at,
        )


class ConversationResponse(BaseModel):
    """Conversation summary metadata."""

    conversation_id: str
    title: str
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def from_entity(cls, conv: Conversation) -> "ConversationResponse":
        return cls(
            conversation_id=conv.conversation_id,
            title=conv.title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )


class ConversationDetailResponse(ConversationResponse):
    """Conversation summary with full message transcript."""

    messages: list[MessageResponse] = Field(default_factory=list)
