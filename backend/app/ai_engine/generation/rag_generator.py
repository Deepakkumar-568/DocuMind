"""Grounded RAG answer generator combining prompts, LLM provider, and citation validation."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.ai_engine.generation.citation_validator import (
    ValidatedCitation,
    strip_all_citations,
    strip_invalid_inline_citations,
    validate_citations,
)
from app.ai_engine.generation.response_safety import (
    SAFE_BLOCKED_ANSWER,
    check_response_safety,
)
from app.ai_engine.prompts.rag_prompts import build_rag_messages
from app.ai_engine.retrieval.semantic_retriever import RetrievedPassage
from app.domain.entities.conversation import EvidenceStatus, Message
from app.domain.interfaces.llm import LLMProvider

INSUFFICIENT_CONTEXT_ANSWER = (
    "The provided documents do not contain sufficient information to answer this question."
)


@dataclass(frozen=True)
class RAGAnswer:
    """Structured RAG response returned by the generator."""

    answer: str
    citations: list[ValidatedCitation]
    retrieved_chunks: list[RetrievedPassage]
    evidence_status: EvidenceStatus
    model_name: str
    invalid_citations: list[str] = field(default_factory=list)
    safety_flagged: bool = False
    safety_reasons: list[str] = field(default_factory=list)
    generation_latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class RAGGenerator:
    """Orchestrates grounded prompt construction, LLM generation, and citation checks."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        *,
        temperature: float = 0.1,
        max_tokens: int = 768,
    ) -> None:
        self._llm = llm_provider
        self._temperature = temperature
        self._max_tokens = max_tokens

    def generate_answer(
        self,
        *,
        question: str,
        passages: list[RetrievedPassage],
        history: list[Message] | None = None,
    ) -> RAGAnswer:
        """Generate a cited, evidence-only answer from retrieved passages."""
        if not passages:
            return RAGAnswer(
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                retrieved_chunks=[],
                evidence_status=EvidenceStatus.INSUFFICIENT,
                model_name=self._llm.model_name,
            )

        messages, source_map = build_rag_messages(
            question=question,
            passages=passages,
            history=history,
        )
        llm_response = self._llm.generate(
            messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

        safety = check_response_safety(
            answer_text=llm_response.content,
            passages=passages,
        )
        if not safety.is_safe:
            return RAGAnswer(
                answer=SAFE_BLOCKED_ANSWER,
                citations=[],
                retrieved_chunks=passages,
                evidence_status=EvidenceStatus.INSUFFICIENT,
                model_name=llm_response.model_name,
                invalid_citations=[],
                safety_flagged=True,
                safety_reasons=safety.reasons,
                generation_latency_ms=llm_response.generation_latency_ms,
                prompt_tokens=llm_response.prompt_tokens,
                completion_tokens=llm_response.completion_tokens,
            )

        validation = validate_citations(llm_response.content, source_map)
        if validation.evidence_status == EvidenceStatus.INSUFFICIENT:
            cleaned_answer = strip_all_citations(llm_response.content)
        else:
            cleaned_answer = strip_invalid_inline_citations(
                llm_response.content,
                validation.invalid_labels,
            )
        return RAGAnswer(
            answer=cleaned_answer,
            citations=validation.citations,
            retrieved_chunks=passages,
            evidence_status=validation.evidence_status,
            model_name=llm_response.model_name,
            invalid_citations=validation.invalid_labels,
            safety_flagged=False,
            safety_reasons=[],
            generation_latency_ms=llm_response.generation_latency_ms,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
        )
