"""Unit tests for tokenizer-aware batching, fast representative sampling, and tree-reduce."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.application.services.research_service import (
    ResearchService,
    _batch_passages_by_tokens,
    _batch_texts_by_tokens,
    _chunk_to_passage,
    _select_representative_chunks,
)
from app.domain.entities.document import Chunk, Document, ProcessingStatus, SourceType
from app.domain.interfaces.llm import LLMResponse


def _make_chunk(idx: int, *, token_count: int = 200, heading: str | None = None, text: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"c{idx}",
        document_id="doc-1",
        collection_id="col-1",
        document_name="paper.pdf",
        source_type=SourceType.PDF,
        extraction_method="pymupdf",
        chunk_index=idx,
        text=text or f"Chunk {idx} technical content about transformer models.",
        token_count=token_count,
        total_token_count=token_count + 2,
        page_number=(idx // 5) + 1,
        section_heading=heading,
    )


def _make_doc(doc_id: str = "doc-1", name: str = "paper.pdf") -> Document:
    return Document(
        document_id=doc_id,
        collection_id="col-1",
        filename=name,
        storage_key=f"doc-1/{name}",
        file_type=SourceType.PDF,
        size_bytes=1024,
        content_hash="abc123",
        processing_status=ProcessingStatus.COMPLETED,
    )


def test_batch_passages_by_tokens_respects_budget() -> None:
    items = [(_chunk_to_passage(_make_chunk(i, token_count=300), i + 1), 300) for i in range(7)]
    batches = _batch_passages_by_tokens(items, token_budget=700)
    # 7 * 300 with budget 700 -> [2, 2, 2, 1]
    assert [len(b) for b in batches] == [2, 2, 2, 1]


def test_select_representative_chunks_caps_preserves_order_and_keywords() -> None:
    chunks = [_make_chunk(i, heading="Body") for i in range(50)]
    chunks[22] = _make_chunk(22, heading="Limitations and Future Work", text="Major limitation is memory.")
    selected = _select_representative_chunks(chunks, mode="limitations", max_chunks=12)

    assert len(selected) == 12
    indices = [c.chunk_index for c in selected]
    # Strictly chronological order
    assert indices == sorted(indices)
    # Keeps opening and closing chunks
    assert 0 in indices and 49 in indices
    # Prioritizes keyword-matching chunk
    assert 22 in indices


def test_batch_texts_by_tokens_splits_for_tree_reduce() -> None:
    texts = ["A" * 1600 for _ in range(5)]  # ~400 estimated tokens each
    groups = _batch_texts_by_tokens(texts, token_budget=900)
    assert [len(g) for g in groups] == [2, 2, 1]


def test_research_service_fast_vs_thorough_and_tree_reduce_telemetry() -> None:
    chunks = [_make_chunk(i, token_count=200) for i in range(40)]
    doc_repo = MagicMock()
    doc_repo.get_by_id.return_value = _make_doc()
    chunk_repo = MagicMock()
    chunk_repo.list_filtered.return_value = chunks

    class _CountingLLM:
        model_name = "mock-3b"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, *, temperature=0.1, max_tokens=512) -> LLMResponse:
            self.calls += 1
            # Return long enough notes (~1,200 chars ~= 300 tokens) to force multi-round tree-reduce
            return LLMResponse(
                content=("Summary point referencing [S1]. " * 40).strip(),
                model_name=self.model_name,
                generation_latency_ms=10.0,
                prompt_tokens=250,
                completion_tokens=100,
                raw_metadata={"load_duration_ms": 50.0 if self.calls == 1 else 0.0},
            )

        def health_check(self) -> bool:
            return True

    # 1. Auto mode on 40 chunks (> 25) selects fast mode (capped at 10 chunks)
    fast_llm = _CountingLLM()
    events: list[dict] = []
    svc = ResearchService(
        document_repo=doc_repo,
        chunk_repo=chunk_repo,
        retriever=MagicMock(),
        llm_provider=fast_llm,
        batch_tokens=600,
        fast_max_chunks=10,
    )
    fast_res = svc.summarize_documents(
        document_ids=["doc-1"],
        mode="single",
        detail_level="auto",
        on_progress=events.append,
    )
    assert fast_res.detail_level_used == "fast"
    assert fast_res.total_chunks == 40
    assert fast_res.chunks_summarized == 10
    assert fast_res.batches_processed == 4  # 10 * 200 tok / 600 budget -> 3+3+3+1
    assert fast_res.used_hierarchical_map_reduce is True
    assert fast_res.reduce_rounds >= 2  # tree-reduce triggered because notes > 600 tokens
    assert fast_res.model_load_ms == 50.0
    assert fast_res.prompt_tokens == fast_llm.calls * 250
    assert fast_res.completion_tokens == fast_llm.calls * 100
    assert events[0]["event"] == "plan"
    assert any(e["event"] == "batch" for e in events)
    assert any(e["event"] == "reduce" for e in events)

    # 2. Thorough mode on the same 40 chunks summarizes every single chunk
    thorough_llm = _CountingLLM()
    svc_t = ResearchService(
        document_repo=doc_repo,
        chunk_repo=chunk_repo,
        retriever=MagicMock(),
        llm_provider=thorough_llm,
        batch_tokens=600,
        fast_max_chunks=10,
    )
    thorough_res = svc_t.summarize_documents(
        document_ids=["doc-1"],
        mode="single",
        detail_level="thorough",
    )
    assert thorough_res.detail_level_used == "thorough"
    assert thorough_res.chunks_summarized == 40
    assert thorough_res.batches_processed > fast_res.batches_processed
