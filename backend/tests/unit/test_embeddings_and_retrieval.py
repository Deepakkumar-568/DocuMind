"""Unit tests for embedding validation, semantic retriever, and retrieval metrics."""

from __future__ import annotations

import math

import pytest

from app.ai_engine.embeddings.sentence_transformer_provider import (
    _validate_and_normalize_vectors,
)
from app.ai_engine.evaluation.retrieval_metrics import (
    doc_recall_at_k,
    document_precision_at_k,
    evaluate_retrieval_dataset,
    passage_recall_at_k,
    precision_at_k,
    reciprocal_rank,
)
from app.ai_engine.retrieval.semantic_retriever import (
    RetrievedPassage,
    SemanticRetriever,
)
from app.domain.interfaces.vector_store import VectorRecord, VectorSearchResult, VectorStoreRepository
from tests.conftest import FakeEmbeddingProvider


class _StubVectorStore(VectorStoreRepository):
    def __init__(self, results: list[VectorSearchResult]) -> None:
        self._results = results
        self.last_kwargs: dict = {}

    def ensure_collection(self, vector_size: int) -> None:
        return None

    def upsert(self, records: list[VectorRecord]) -> int:
        return len(records)

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        self.last_kwargs = {
            "top_k": top_k,
            "collection_id": collection_id,
            "document_ids": document_ids,
            "score_threshold": score_threshold,
        }
        return self._results

    def delete_by_document(self, document_id: str) -> None:
        return None

    def delete_by_collection(self, collection_id: str) -> None:
        return None

    def health_check(self) -> bool:
        return True


def test_validate_and_normalize_vectors_enforces_unit_norm_and_dim() -> None:
    out = _validate_and_normalize_vectors([[3.0, 4.0]], expected_dim=2)
    assert math.isclose(out[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(out[0][1], 0.8, rel_tol=1e-6)
    assert math.isclose(math.sqrt(sum(v * v for v in out[0])), 1.0, rel_tol=1e-6)

    with pytest.raises(ValueError, match="dimension mismatch"):
        _validate_and_normalize_vectors([[1.0, 2.0, 3.0]], expected_dim=2)

    with pytest.raises(ValueError, match="zero or non-finite"):
        _validate_and_normalize_vectors([[0.0, 0.0]], expected_dim=2)


def test_retriever_deduplicates_passages_and_preserves_metadata() -> None:
    stub_results = [
        VectorSearchResult("c1", "d1", "col1", "Duplicate passage text.", 0.91, {"document_name": "a.pdf", "page_number": 1}),
        VectorSearchResult("c2", "d1", "col1", "  duplicate passage text. ", 0.89, {"document_name": "a.pdf", "page_number": 2}),
        VectorSearchResult("c3", "d2", "col1", "Second unique passage.", 0.82, {"document_name": "b.txt", "line_range": [1, 3]}),
    ]
    store = _StubVectorStore(stub_results)
    retriever = SemanticRetriever(
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=store,
    )
    response = retriever.retrieve(
        "test query",
        top_k=2,
        collection_id="col1",
        document_ids=["d1", "d2"],
        score_threshold=0.5,
    )
    assert len(response.passages) == 2
    assert response.passages[0].chunk_id == "c1"
    assert response.passages[0].rank == 1
    assert response.passages[1].chunk_id == "c3"
    assert response.passages[1].rank == 2
    assert response.debug["duplicates_removed"] == 1
    assert response.retrieval_latency_ms >= 0.0
    assert store.last_kwargs["collection_id"] == "col1"
    assert store.last_kwargs["document_ids"] == ["d1", "d2"]
    assert store.last_kwargs["score_threshold"] == 0.5


def test_custom_retrieval_metrics_match_hand_calculated_values() -> None:
    passages = [
        RetrievedPassage(1, "c1", "d1", "col", "Unrelated intro text.", 0.80, {"document_name": "noise.pdf"}),
        RetrievedPassage(2, "c2", "d2", "col", "Key finding alpha is 42.", 0.75, {"document_name": "a.pdf"}),
        RetrievedPassage(3, "c3", "d3", "col", "Secondary note beta.", 0.60, {"document_name": "b.txt"}),
    ]
    docs = [p.source_location["document_name"] for p in passages]
    texts = [p.text for p in passages]

    assert doc_recall_at_k(docs, ["a.pdf", "b.txt"], 1) == 0.0
    assert doc_recall_at_k(docs, ["a.pdf", "b.txt"], 2) == 0.5
    assert doc_recall_at_k(docs, ["a.pdf", "b.txt"], 3) == 1.0

    assert passage_recall_at_k(texts, ["alpha is 42", "beta"], 2) == 0.5
    assert passage_recall_at_k(texts, ["alpha is 42", "beta"], 3) == 1.0

    assert math.isclose(precision_at_k(passages, ["a.pdf", "b.txt"], ["alpha is 42", "beta"], 2), 0.5)
    assert math.isclose(document_precision_at_k(docs, ["a.pdf", "b.txt"], 3), 2 / 3)
    assert math.isclose(reciprocal_rank(passages, ["alpha is 42"]), 0.5)
    assert reciprocal_rank(passages, ["not present anywhere"]) == 0.0


def test_evaluate_retrieval_dataset_excludes_unanswerable_from_recall_and_mrr() -> None:
    stub_results = [
        VectorSearchResult("c1", "d1", "col", "Transformer has 6 encoder layers.", 0.88, {"document_name": "p.pdf"}),
    ]
    retriever = SemanticRetriever(
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=_StubVectorStore(stub_results),
    )
    dataset = {
        "dataset_version": "test",
        "questions": [
            {
                "question_id": "q1",
                "question": "How many layers?",
                "category": "direct_factual",
                "answerability_status": "answerable",
                "expected_sources": ["p.pdf"],
                "relevant_passages": ["6 encoder layers"],
            },
            {
                "question_id": "q2",
                "question": "Unknown fact?",
                "category": "unanswerable",
                "answerability_status": "unanswerable",
                "expected_sources": [],
                "relevant_passages": [],
            },
        ],
    }
    report = evaluate_retrieval_dataset(dataset=dataset, retriever=retriever, k_values=(1, 3))
    assert report["summary"]["answerable_questions"] == 1
    assert report["summary"]["unanswerable_questions"] == 1
    assert report["summary"]["doc_recall_at_k"]["@1"] == 1.0
    assert report["summary"]["mrr"] == 1.0
    assert report["summary"]["score_distribution"]["unanswerable_top1_mean"] == 0.88
