"""Grounded RAG chat and conversation management REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_app_settings, get_chat_service, get_llm_provider
from app.application.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ChatStatusResponse,
    CitationSchema,
    ConversationDetailResponse,
    ConversationResponse,
    MessageResponse,
)
from app.application.schemas.retrieval import RetrievedPassageSchema
from app.application.services.chat_service import ChatService
from app.core.config import Settings
from app.core.exceptions import DocuMindError
from app.domain.interfaces.llm import LLMProvider

router = APIRouter(tags=["chat"])


@router.get(
    "/chat/status",
    response_model=ChatStatusResponse,
    summary="Check native Ollama LLM service connectivity",
)
def chat_status(
    settings: Settings = Depends(get_app_settings),
    llm: LLMProvider = Depends(get_llm_provider),
) -> ChatStatusResponse:
    return ChatStatusResponse(
        ollama_base_url=settings.ollama_base_url,
        model_name=llm.model_name,
        reachable=llm.health_check(),
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a grounded natural-language question with source citations",
)
def chat_ask(
    payload: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    if not payload.question.strip():
        raise DocuMindError(
            "Question cannot be blank.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="empty_question",
        )

    turn = service.ask(
        question=payload.question,
        conversation_id=payload.conversation_id,
        collection_id=payload.collection_id,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        score_threshold=payload.score_threshold,
    )
    ans = turn.rag_answer
    return ChatResponse(
        conversation_id=turn.conversation.conversation_id,
        message_id=turn.assistant_message.message_id,
        answer=ans.answer,
        citations=[CitationSchema(**c.to_dict()) for c in ans.citations],
        retrieved_chunks=[
            RetrievedPassageSchema(
                rank=p.rank,
                chunk_id=p.chunk_id,
                document_id=p.document_id,
                collection_id=p.collection_id,
                text=p.text,
                score=round(p.score, 6),
                source_location=p.source_location,
            )
            for p in ans.retrieved_chunks
        ],
        evidence_status=ans.evidence_status,
        model_name=ans.model_name,
        invalid_citations=ans.invalid_citations,
        safety_flagged=ans.safety_flagged,
        safety_reasons=ans.safety_reasons,
        retrieval_latency_ms=turn.retrieval_latency_ms,
        generation_latency_ms=ans.generation_latency_ms,
        prompt_tokens=ans.prompt_tokens,
        completion_tokens=ans.completion_tokens,
    )


@router.get(
    "/conversations",
    response_model=list[ConversationResponse],
    summary="List all chat conversations",
)
def list_conversations(
    service: ChatService = Depends(get_chat_service),
) -> list[ConversationResponse]:
    return [ConversationResponse.from_entity(c) for c in service.list_conversations()]


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Fetch a conversation and its message history",
)
def get_conversation(
    conversation_id: str,
    service: ChatService = Depends(get_chat_service),
) -> ConversationDetailResponse:
    conv, messages = service.get_conversation_with_messages(conversation_id)
    return ConversationDetailResponse(
        conversation_id=conv.conversation_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[MessageResponse.from_entity(m) for m in messages],
    )


@router.delete(
    "/conversations/{conversation_id}/messages",
    status_code=status.HTTP_200_OK,
    summary="Clear all messages inside a conversation",
)
def clear_conversation_messages(
    conversation_id: str,
    service: ChatService = Depends(get_chat_service),
) -> dict[str, int]:
    deleted = service.clear_conversation(conversation_id)
    return {"deleted_messages": deleted}


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation and all its messages",
)
def delete_conversation(
    conversation_id: str,
    service: ChatService = Depends(get_chat_service),
) -> Response:
    service.delete_conversation(conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
