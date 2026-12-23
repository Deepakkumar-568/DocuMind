"""Unit tests for BM25 retrieval, hybrid RRF fusion, and cross-encoder reranking."""

from __future__ import annotations

from app.ai_engine.reranking.cross_encoder_reranker import Reranker, RerankingRetriever
from app.ai_engine.retrieval.bm25_retriever import BM25Retriever, tokenize_for_bm25
from app.ai_engine.retrieval.hybrid_retriever import HybridRetriever
from app.ai_engine.retrieval.semantic_retriever import RetrievalResponse, RetrievedPassage
from app.domain.entities.document import Chunk, SourceType
from app.domain.interfaces.repositories import ChunkRepository


class _InMemoryChunkRepo(ChunkRepository):
    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks

    def replace_for_document(self, document_id: str, chunks: list[Chunk]) -> int:
        return len(chunks)

    def list_by_document(self, document_id: str) -> list[Chunk]:
        return [c for c in self._chunks if c.document_id == document_id]

    def list_filtered(
        self,
        *,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[Chunk]:
        out = self._chunks
        if collection_id is not None:
            out = [c for c in out if c.collection_id == collection_id]
        if document_ids:
            out = [c for c in out if c.document_id in set(document_ids)]
        return out

    def delete_by_document(self, document_id: str) -> int:
        return 0


class _FixedRetriever:
    def __init__(self, strategy: str, passages: list[RetrievedPassage]) -> None:
        self._strategy = strategy
        self._passages = passages

    def retrieve(self, query: str, **kwargs) -> RetrievalResponse:
        top_k = kwargs.get("top_k", 5)
        return RetrievalResponse(
            query=query,
            strategy=self._strategy,
            passages=self._passages[:top_k],
            retrieval_latency_ms=1.0,
        )


class _FakeReranker(Reranker):
    @property
    def model_name(self) -> str:
        return "fake-reranker-v1"

    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        *,
        top_k: int,
    ) -> list[RetrievedPassage]:
        # Reverse incoming order deliberately to confirm reranker controls final ranking.
        reversed_list = list(reversed(passages))[:top_k]
        return [
            RetrievedPassage(
                rank=idx,
                chunk_id=p.chunk_id,
                document_id=p.document_id,
                collection_id=p.collection_id,
                text=p.text,
                score=float(10 - idx),
                source_location=p.source_location,
            )
            for idx, p in enumerate(reversed_list, start=1)
        ]


def _make_chunk(cid: str, doc_id: str, text: str, *, col_id: str = "col1") -> Chunk:
    return Chunk(
        chunk_id=cid,
        document_id=doc_id,
        collection_id=col_id,
        chunk_index=0,
        text=text,
        token_count=10,
        total_token_count=12,
        source_type=SourceType.TXT,
        document_name=f"{doc_id}.txt",
        extraction_method="plain_text",
        line_range=(1, 2),
        section_heading="Notes",
    )


def test_bm25_tokenization_preserves_technical_terms_and_ranks_exact_match() -> None:
    tokens = tokenize_for_bm25("BAAI/bge-small-en-v1.5 uses d_k and Recall@5.")
    assert "baai/bge-small-en-v1.5" in tokens
    assert "d_k" in tokens
    assert "recall@5" in tokens

    chunks = [
        _make_chunk("c1", "d1", "General notes about neural networks and gradients."),
        _make_chunk("c2", "d2", "Hyperparameter beta2 = 0.98 and epsilon = 1e-9 in Adam."),
        _make_chunk("c3", "d3", "Other collection beta2 = 0.98 note.", col_id="col2"),
    ]
    bm25 = BM25Retriever(chunk_repo=_InMemoryChunkRepo(chunks))
    res = bm25.retrieve("beta2 1e-9", top_k=5, collection_id="col1")
    assert res.strategy == "bm25"
    assert [p.chunk_id for p in res.passages] == ["c2"]
    assert "page_number" not in res.passages[0].source_location


def test_hybrid_rrf_boosts_passages_found_by_both_dense_and_bm25() -> None:
    p_a = RetrievedPassage(1, "cA", "d1", "col1", "Alpha only dense", 0.95, {"document_name": "d1.txt"})
    p_b = RetrievedPassage(2, "cB", "d2", "col1", "Beta in both retrievers", 0.80, {"document_name": "d2.txt"})
    p_c = RetrievedPassage(1, "cC", "d3", "col1", "Gamma only bm25", 5.2, {"document_name": "d3.txt"})

    hybrid = HybridRetriever(
        dense_retriever=_FixedRetriever("dense_vector", [p_a, p_b]),  # type: ignore[arg-type]
        bm25_retriever=_FixedRetriever("bm25", [p_c, p_b]),  # type: ignore[arg-type]
        rrf_k=60,
    )
    res = hybrid.retrieve("query", top_k=3)
    assert res.strategy == "hybrid_rrf"
    # cB appears at rank 2 in BOTH lists -> highest combined RRF score (2/62 > 1/61).
    assert res.passages[0].chunk_id == "cB"
    assert res.debug["top_ranks"]["cB"]["dense_rank"] == 2
    assert res.debug["top_ranks"]["cB"]["bm25_rank"] == 2


def test_reranking_retriever_applies_reranker_order() -> None:
    p1 = RetrievedPassage(1, "c1", "d1", "col1", "First", 0.9, {})
    p2 = RetrievedPassage(2, "c2", "d2", "col1", "Second", 0.8, {})
    rr = RerankingRetriever(
        base_retriever=_FixedRetriever("hybrid_rrf", [p1, p2]),
        reranker=_FakeReranker(),
    )
    res = rr.retrieve("q", top_k=2)
    assert res.strategy == "hybrid_rrf+rerank"
    assert [p.chunk_id for p in res.passages] == ["c2", "c1"]
    assert res.debug["reranker_model"] == "fake-reranker-v1"
