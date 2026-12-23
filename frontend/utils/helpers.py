"""Pure formatting and aggregation helpers for Streamlit UI pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVAL_RESULTS_DIR = Path(__file__).resolve().parents[2] / "evaluation" / "results"


def format_bytes(num_bytes: int | None) -> str:
    if not num_bytes or num_bytes < 0:
        return "0 B"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def format_source_location_display(source_location: dict[str, Any] | None) -> str:
    """Display source-specific location faithfully without ever inventing page numbers."""
    if not source_location:
        return "Source location unavailable"

    source_type = str(source_location.get("source_type", "")).lower()
    heading = source_location.get("section_heading")
    parts: list[str] = []

    if source_type == "pdf":
        page = source_location.get("page_number")
        if page is not None:
            parts.append(f"p. {page}")
        if heading:
            parts.append(str(heading))
    elif source_type == "docx":
        if heading:
            parts.append(str(heading))
        para = source_location.get("paragraph_index")
        if para is not None:
            parts.append(f"paragraph {para}")
    elif source_type == "txt":
        if heading:
            parts.append(str(heading))
        line_range = source_location.get("line_range")
        if isinstance(line_range, (list, tuple)) and len(line_range) == 2:
            start, end = line_range[0], line_range[1]
            parts.append(f"line {start}" if start == end else f"lines {start}-{end}")
        para = source_location.get("paragraph_index")
        if para is not None:
            parts.append(f"paragraph {para}")

    return ", ".join(parts) if parts else "Source location unavailable"


def build_status_counts(documents: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"pending": 0, "processing": 0, "completed": 0, "failed": 0}
    for doc in documents:
        status = str(doc.get("processing_status", "")).lower()
        if status in counts:
            counts[status] += 1
    return counts


def filter_documents(
    documents: list[dict[str, Any]],
    *,
    search_query: str = "",
    file_type: str = "all",
) -> list[dict[str, Any]]:
    needle = search_query.strip().lower()
    ft = file_type.strip().lower()
    filtered: list[dict[str, Any]] = []
    for doc in documents:
        if ft != "all" and str(doc.get("file_type", "")).lower() != ft:
            continue
        if needle and needle not in str(doc.get("filename", "")).lower():
            continue
        filtered.append(doc)
    return filtered


def build_trusted_citations(message_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ONLY validated citations for non-flagged, non-abstaining responses.

    Defense-in-depth at the UI layer:
    - Never surface citations if `safety_flagged` is True or `evidence_status == 'insufficient'`.
    - Exclude any citation lacking a `chunk_id` or `source_label`.
    """
    if message_payload.get("safety_flagged"):
        return []
    if str(message_payload.get("evidence_status", "")).lower() == "insufficient":
        return []
    raw_citations = message_payload.get("citations") or []
    trusted: list[dict[str, Any]] = []
    for cite in raw_citations:
        if not isinstance(cite, dict):
            continue
        if not cite.get("chunk_id") or not cite.get("source_label"):
            continue
        trusted.append(cite)
    return trusted


def load_eval_artifact(filename: str, results_dir: Path | None = None) -> dict[str, Any] | None:
    """Safely read a real saved JSON evaluation artifact (never fabricates fallback data)."""
    path = (results_dir or EVAL_RESULTS_DIR) / filename
    if not path.exists():
        return None
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None
