"""Unit tests for frontend display helpers and architectural boundary rules."""

from __future__ import annotations

from pathlib import Path

from frontend.utils.helpers import (
    build_status_counts,
    build_trusted_citations,
    filter_documents,
    format_bytes,
    format_source_location_display,
    load_eval_artifact,
)

FRONTEND_DIR = Path(__file__).resolve().parents[3] / "frontend"


def test_source_location_display_never_invents_pages_for_docx_or_txt() -> None:
    assert (
        format_source_location_display(
            {"source_type": "pdf", "page_number": 2, "section_heading": "Methods"}
        )
        == "p. 2, Methods"
    )
    docx_loc = format_source_location_display(
        {"source_type": "docx", "section_heading": "Overview", "paragraph_index": 5}
    )
    assert docx_loc == "Overview, paragraph 5"
    assert "p." not in docx_loc

    txt_loc = format_source_location_display(
        {"source_type": "txt", "section_heading": "Metrics", "line_range": [9, 11]}
    )
    assert txt_loc == "Metrics, lines 9-11"
    assert "p." not in txt_loc

    assert format_source_location_display({}) == "Source location unavailable"


def test_build_trusted_citations_hides_flagged_insufficient_and_incomplete_items() -> None:
    valid_cite = {
        "source_label": "S1",
        "chunk_id": "c1",
        "document_name": "paper.pdf",
        "location_text": "p. 1",
    }
    # Safety-flagged response must NEVER surface citations.
    assert (
        build_trusted_citations(
            {"safety_flagged": True, "evidence_status": "insufficient", "citations": [valid_cite]}
        )
        == []
    )
    # Insufficient response must NEVER surface citations.
    assert (
        build_trusted_citations(
            {"safety_flagged": False, "evidence_status": "insufficient", "citations": [valid_cite]}
        )
        == []
    )
    # Incomplete citations missing chunk_id or source_label must be excluded.
    bad_cite = {"document_name": "ghost.pdf", "location_text": "p. 9"}
    kept = build_trusted_citations(
        {"safety_flagged": False, "evidence_status": "supported", "citations": [valid_cite, bad_cite]}
    )
    assert kept == [valid_cite]


def test_filter_status_bytes_and_real_eval_artifact_loader() -> None:
    docs = [
        {"filename": "Transformer.pdf", "file_type": "pdf", "processing_status": "completed"},
        {"filename": "Notes.txt", "file_type": "txt", "processing_status": "failed"},
    ]
    assert build_status_counts(docs) == {
        "pending": 0,
        "processing": 0,
        "completed": 1,
        "failed": 1,
    }
    assert len(filter_documents(docs, search_query="trans")) == 1
    assert len(filter_documents(docs, file_type="txt")) == 1
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert load_eval_artifact("does_not_exist.json") is None
    assert load_eval_artifact("e1_dense_bge_small.json") is not None


def test_frontend_has_zero_backend_or_ai_engine_imports() -> None:
    forbidden = (
        "from app.",
        "import app.",
        "qdrant_client",
        "sentence_transformers",
        "pymupdf",
        "sqlalchemy",
    )
    py_files = list(FRONTEND_DIR.rglob("*.py"))
    assert len(py_files) >= 5
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden import {token!r} found in {py_file}"
