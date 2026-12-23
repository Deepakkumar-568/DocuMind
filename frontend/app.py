"""DocuMind Dashboard — primary Streamlit entry point."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from frontend.components.layout import (  # noqa: E402
    inject_theme,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_title,
    render_sidebar_brand,
    render_status_pill,
)
from frontend.utils.api_client import APIClientError, DocuMindAPIClient  # noqa: E402
from frontend.utils.helpers import build_status_counts, format_bytes  # noqa: E402

st.set_page_config(
    page_title="DocuMind — Document Intelligence",
    page_icon="DM",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()

client = DocuMindAPIClient()

with st.sidebar:
    render_sidebar_brand()
    st.caption(f"Backend: `{client.base_url}`")
    if st.button("Refresh Status", width="stretch"):
        st.rerun()

render_page_header(
    "Dashboard",
    "System health, indexed collections, document processing status, and recent research activity.",
    eyebrow="Overview",
)

# 1. Service Health Strip
try:
    health = client.get_health()
    chat_status: dict = {"reachable": False, "model_name": "unavailable"}
    try:
        chat_status = client.get_chat_status()
    except APIClientError:
        pass

    pills = [
        render_status_pill(
            f"API {health.get('status', 'unknown').title()}",
            "ok" if health.get("status") == "healthy" else "warn",
            with_dot=True,
        ),
        render_status_pill(
            f"SQLite {health.get('database', 'unknown')}",
            "ok" if health.get("database") == "ok" else "err",
            with_dot=True,
        ),
        render_status_pill(
            f"Qdrant ({health.get('vector_store_mode', 'local')}) {health.get('vector_store', 'unknown')}",
            "ok" if health.get("vector_store") == "ok" else "err",
            with_dot=True,
        ),
        render_status_pill(
            f"Ollama {chat_status.get('model_name', '')} · {'ready' if chat_status.get('reachable') else 'offline'}",
            "ok" if chat_status.get("reachable") else "warn",
            with_dot=True,
        ),
    ]
    st.markdown(f'<div class="dm-pill-row">{"".join(pills)}</div>', unsafe_allow_html=True)
except APIClientError as exc:
    st.error(
        f"Cannot connect to DocuMind backend: {exc.message}\n\n"
        "Start the API with: `uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000`"
    )
    st.stop()

# 2. Load Live Counts & Recent Activity
try:
    with st.spinner("Loading workspace summary..."):
        collections = client.list_collections()
        documents = client.list_documents()
        conversations = client.list_conversations()
except APIClientError as exc:
    st.error(f"Failed to load dashboard metrics: {exc.message}")
    st.stop()

status_counts = build_status_counts(documents)
total_chunks = sum(int(d.get("chunk_count") or 0) for d in documents)
total_bytes = sum(int(d.get("size_bytes") or 0) for d in documents)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Collections", len(collections), "Organised document spaces")
with k2:
    render_kpi_card("Documents", len(documents), format_bytes(total_bytes) if total_bytes else "No files uploaded")
with k3:
    render_kpi_card("Indexed Chunks", f"{total_chunks:,}", f"{status_counts['completed']} completed docs")
with k4:
    render_kpi_card("Conversations", len(conversations), "Saved research threads")

st.write("")
left, right = st.columns([1.05, 2.0])

with left:
    render_section_title("Processing Status")
    status_df = pd.DataFrame(
        [
            {"Status": "Completed", "Count": status_counts["completed"]},
            {"Status": "Processing", "Count": status_counts["processing"]},
            {"Status": "Pending", "Count": status_counts["pending"]},
            {"Status": "Failed", "Count": status_counts["failed"]},
        ]
    )
    st.dataframe(status_df, hide_index=True, width="stretch")
    if status_counts["failed"] > 0:
        st.warning(
            f"{status_counts['failed']} document(s) failed ingestion. "
            "Open Document Library to inspect errors or retry processing."
        )

    st.write("")
    render_section_title("Quick Navigation")
    st.markdown(
        '<div class="dm-panel" style="font-size:0.86rem;line-height:1.6;color:#334155;">'
        "<strong>Document Library</strong> — Upload, preview chunks, and manage collections.<br/>"
        "<strong>AI Research Chat</strong> — Ask cited questions across selected documents.<br/>"
        "<strong>Research Analysis</strong> — Streamed summaries &amp; multi-document comparison.<br/>"
        "<strong>Evaluation Center</strong> — Inspect saved retrieval, latency &amp; safety reports."
        "</div>",
        unsafe_allow_html=True,
    )

with right:
    render_section_title("Recent Documents")
    if not documents:
        render_empty_state(
            "No documents indexed yet",
            "Open Document Library in the sidebar to create a collection and upload PDF, DOCX, or TXT files.",
        )
    else:
        col_map = {c["collection_id"]: c["name"] for c in collections}
        recent_rows = [
            {
                "Filename": d["filename"],
                "Type": str(d["file_type"]).upper(),
                "Collection": col_map.get(d["collection_id"], "Unknown"),
                "Status": str(d["processing_status"]).title(),
                "Chunks": int(d.get("chunk_count") or 0),
                "Size": format_bytes(d.get("size_bytes")),
            }
            for d in documents[:10]
        ]
        st.dataframe(pd.DataFrame(recent_rows), hide_index=True, width="stretch")

    st.write("")
    render_section_title("Recent Research Conversations")
    if not conversations:
        render_empty_state(
            "No conversations yet",
            "Open AI Research Chat to ask grounded questions backed by verifiable citations.",
        )
    else:
        conv_rows = [
            {
                "Title": c["title"],
                "Updated": str(c.get("updated_at") or "")[:19].replace("T", " "),
            }
            for c in conversations[:6]
        ]
        st.dataframe(pd.DataFrame(conv_rows), hide_index=True, width="stretch")
