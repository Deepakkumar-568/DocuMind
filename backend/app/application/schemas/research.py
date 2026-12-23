"""Schemas for hierarchical document summarization and multi-document comparison."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.application.schemas.chat import CitationSchema
from app.domain.entities.conversation import EvidenceStatus

SummaryMode = Literal[
    "single",
    "multi",
    "section",
    "findings",
    "methodology",
    "limitations",
]

SummaryDetailLevel = Literal["auto", "fast", "thorough"]


class SummarizeRequest(BaseModel):
    """Payload to summarize one or more indexed documents."""

    document_ids: list[str] = Field(..., min_length=1, max_length=10)
    mode: SummaryMode = "single"
    section_heading: str | None = Field(default=None, max_length=200)
    detail_level: SummaryDetailLevel = "auto"


class SummarizeResponse(BaseModel):
    """Grounded summary response with validated source citations and performance telemetry."""

    mode: SummaryMode
    document_ids: list[str]
    document_names: list[str]
    summary: str
    citations: list[CitationSchema]
    evidence_status: EvidenceStatus
    model_name: str
    batches_processed: int
    used_hierarchical_map_reduce: bool
    detail_level_used: str = "thorough"
    total_chunks: int = 0
    chunks_summarized: int = 0
    reduce_rounds: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_load_ms: float = 0.0
    invalid_citations: list[str] = Field(default_factory=list)
    safety_flagged: bool = False
    safety_reasons: list[str] = Field(default_factory=list)
    generation_latency_ms: float


class CompareRequest(BaseModel):
    """Payload to compare 2 or more indexed research documents."""

    document_ids: list[str] = Field(..., min_length=2, max_length=6)
    dimensions: list[str] | None = Field(
        default=None,
        description="Optional subset of comparison dimensions.",
    )


class ComparisonRowSchema(BaseModel):
    """Single row of the structured multi-document comparison table."""

    dimension: str
    values: dict[str, str]
    citations_by_document: dict[str, list[dict[str, Any]]]


class CompareResponse(BaseModel):
    """Structured multi-document comparison table grounded in retrieved evidence."""

    document_ids: list[str]
    document_names: list[str]
    dimensions: list[str]
    comparison_table: list[ComparisonRowSchema]
    model_name: str
    generation_latency_ms: float
