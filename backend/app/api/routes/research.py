"""Research analysis REST endpoints (summarization, streaming progress, and comparison)."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Iterator

from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_research_service
from app.application.schemas.chat import CitationSchema
from app.application.schemas.research import (
    CompareRequest,
    CompareResponse,
    ComparisonRowSchema,
    SummarizeRequest,
    SummarizeResponse,
)
from app.application.services.research_service import ResearchService, SummaryResult
from app.core.exceptions import DocuMindError

router = APIRouter(prefix="/research", tags=["research"])


def _to_summarize_response(res: SummaryResult) -> SummarizeResponse:
    return SummarizeResponse(
        mode=res.mode,  # type: ignore[arg-type]
        document_ids=res.document_ids,
        document_names=res.document_names,
        summary=res.summary,
        citations=[CitationSchema(**c.to_dict()) for c in res.citations],
        evidence_status=res.evidence_status,
        model_name=res.model_name,
        batches_processed=res.batches_processed,
        used_hierarchical_map_reduce=res.used_hierarchical_map_reduce,
        detail_level_used=res.detail_level_used,
        total_chunks=res.total_chunks,
        chunks_summarized=res.chunks_summarized,
        reduce_rounds=res.reduce_rounds,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        model_load_ms=res.model_load_ms,
        invalid_citations=res.invalid_citations,
        safety_flagged=res.safety_flagged,
        safety_reasons=res.safety_reasons,
        generation_latency_ms=res.generation_latency_ms,
    )


@router.post(
    "/summarize",
    response_model=SummarizeResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate a grounded single, multi-document, or section summary",
)
def summarize_documents(
    payload: SummarizeRequest,
    service: ResearchService = Depends(get_research_service),
) -> SummarizeResponse:
    res = service.summarize_documents(
        document_ids=payload.document_ids,
        mode=payload.mode,
        section_heading=payload.section_heading,
        detail_level=payload.detail_level,
    )
    return _to_summarize_response(res)


@router.post(
    "/summarize/stream",
    summary="Stream real-time NDJSON progress events while summarizing documents",
)
def summarize_documents_stream(
    payload: SummarizeRequest,
    service: ResearchService = Depends(get_research_service),
) -> StreamingResponse:
    event_queue: queue.Queue[dict | None] = queue.Queue()

    def _worker() -> None:
        try:
            res = service.summarize_documents(
                document_ids=payload.document_ids,
                mode=payload.mode,
                section_heading=payload.section_heading,
                detail_level=payload.detail_level,
                on_progress=event_queue.put,
            )
            event_queue.put(
                {
                    "event": "done",
                    "result": _to_summarize_response(res).model_dump(mode="json"),
                }
            )
        except DocuMindError as exc:
            event_queue.put({"event": "error", "code": exc.error_code, "message": exc.message})
        except Exception as exc:
            event_queue.put({"event": "error", "code": "summarization_error", "message": str(exc)})
        finally:
            event_queue.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _stream() -> Iterator[str]:
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield json.dumps(item) + "\n"

    return StreamingResponse(_stream(), media_type="application/x-ndjson")


@router.post(
    "/compare",
    response_model=CompareResponse,
    status_code=status.HTTP_200_OK,
    summary="Compare 2+ research documents across structured dimensions with citations",
)
def compare_documents(
    payload: CompareRequest,
    service: ResearchService = Depends(get_research_service),
) -> CompareResponse:
    res = service.compare_documents(
        document_ids=payload.document_ids,
        dimensions=payload.dimensions,
    )
    return CompareResponse(
        document_ids=res.document_ids,
        document_names=res.document_names,
        dimensions=res.dimensions,
        comparison_table=[
            ComparisonRowSchema(
                dimension=row.dimension,
                values=row.values,
                citations_by_document=row.citations_by_document,
            )
            for row in res.comparison_table
        ],
        model_name=res.model_name,
        generation_latency_ms=res.generation_latency_ms,
    )
