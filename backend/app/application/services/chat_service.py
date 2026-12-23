"""Chat orchestration service independent of any specific LLM provider."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from app.ai_engine.generation.rag_generator import RAGAnswer, RAGGenerator
from app.ai_engine.retrieval.semantic_retriever import SemanticRetriever
from app.domain.entities.conversation import Conversation, Message, MessageRole
from app.domain.exceptions import EntityNotFoundError
from app.domain.interfaces.llm import LLMProvider
from app.domain.interfaces.repositories import ConversationRepository


@dataclass(frozen=True)
class ChatTurnResult:
    """Combined retrieval, generation, and persisted message metadata."""

    conversation: Conversation
    assistant_message: Message
    rag_answer: RAGAnswer
    retrieval_latency_ms: float


class ChatService:
    """Coordinates retrieval, grounded generation, and conversation persistence."""

    def __init__(
        self,
        *,
        conversation_repo: ConversationRepository,
        retriever: SemanticRetriever,
        llm_provider: LLMProvider,
        temperature: float = 0.1,
        max_tokens: int = 768,
    ) -> None:
        self._conversations = conversation_repo
        self._retriever = retriever
        self._generator = RAGGenerator(
            llm_provider=llm_provider,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def ask(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> ChatTurnResult:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        if conversation_id is not None:
            conversation = self.get_conversation(conversation_id)
            history = self._conversations.list_messages(conversation.conversation_id)
        else:
            title = cleaned_question[:80] + ("..." if len(cleaned_question) > 80 else "")
            conversation = self._conversations.create_conversation(
                Conversation(conversation_id=uuid4().hex, title=title)
            )
            history = []

        retrieval_res = self._retriever.retrieve(
            cleaned_question,
            top_k=top_k,
            collection_id=collection_id,
            document_ids=document_ids,
            score_threshold=score_threshold,
        )

        rag_answer = self._generator.generate_answer(
            question=cleaned_question,
            passages=retrieval_res.passages,
            history=history,
        )

        # Persist user & assistant messages only after generation succeeds so
        # failed Ollama calls do not leave dangling unanswered turns.
        self._conversations.add_message(
            Message(
                message_id=uuid4().hex,
                conversation_id=conversation.conversation_id,
                role=MessageRole.USER,
                content=cleaned_question,
            )
        )
        assistant_msg = self._conversations.add_message(
            Message(
                message_id=uuid4().hex,
                conversation_id=conversation.conversation_id,
                role=MessageRole.ASSISTANT,
                content=rag_answer.answer,
                citations=[c.to_dict() for c in rag_answer.citations],
                evidence_status=rag_answer.evidence_status,
                model_name=rag_answer.model_name,
                safety_flagged=rag_answer.safety_flagged,
                safety_reasons=list(rag_answer.safety_reasons),
            )
        )

        return ChatTurnResult(
            conversation=conversation,
            assistant_message=assistant_msg,
            rag_answer=rag_answer,
            retrieval_latency_ms=retrieval_res.retrieval_latency_ms,
        )

    def get_conversation(self, conversation_id: str) -> Conversation:
        conv = self._conversations.get_conversation(conversation_id)
        if conv is None:
            raise EntityNotFoundError(f"Conversation '{conversation_id}' not found.")
        return conv

    def list_conversations(self) -> list[Conversation]:
        return self._conversations.list_conversations()

    def get_conversation_with_messages(
        self, conversation_id: str
    ) -> tuple[Conversation, list[Message]]:
        conv = self.get_conversation(conversation_id)
        return conv, self._conversations.list_messages(conversation_id)

    def clear_conversation(self, conversation_id: str) -> int:
        self.get_conversation(conversation_id)
        return self._conversations.clear_messages(conversation_id)

    def delete_conversation(self, conversation_id: str) -> None:
        self.get_conversation(conversation_id)
        self._conversations.delete_conversation(conversation_id)
