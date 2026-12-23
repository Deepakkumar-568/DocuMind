"""Pure Python domain entities for conversations and chat messages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class MessageRole(str, Enum):
    """Supported roles inside a conversation transcript."""

    USER = "user"
    ASSISTANT = "assistant"


class EvidenceStatus(str, Enum):
    """Whether retrieved evidence adequately supports an assistant answer."""

    SUPPORTED = "supported"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class Conversation:
    """A multi-turn chat thread owned by DocuMind."""

    conversation_id: str
    title: str
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True)
class Message:
    """A single user or assistant turn persisted inside a conversation."""

    message_id: str
    conversation_id: str
    role: MessageRole
    content: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    evidence_status: EvidenceStatus | None = None
    model_name: str | None = None
    safety_flagged: bool = False
    safety_reasons: list[str] = field(default_factory=list)
    created_at: datetime | None = None
