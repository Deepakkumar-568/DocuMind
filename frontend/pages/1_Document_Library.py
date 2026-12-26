"""Document Library page — collections, multi-file upload, preview, retry, and deletion."""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from frontend.components.layout import (  # noqa: E402
    inject_theme,
    render_empty_state,
    render_page_header,
    render_section_title,
    render_sidebar_brand,
    render_status_pill,
)
from frontend.utils.api_client import APIClientError, DocuMindAPIClient  # noqa: E402
from frontend.utils.helpers import (  # noqa: E402
    filter_documents,
    format_bytes,
    format_source_location_display,
)

st.set_page_config(page_title="Document Library — DocuMind", page_icon="DM", layout="wide")
inject_theme()

client = DocuMindAPIClient()

with st.sidebar:
    render_sidebar_brand()
    st.caption("Upload PDF, DOCX, and TXT files. Extracted text is tokenizer-chunked and embedded on the backend.")

render_page_header(
    "Document Library",
    "Manage collections, ingest documents, inspect chunk metadata, retry failures, and delete records cleanly.",
    eyebrow="Workspace",
)

# ------------------------------------------------------------------
# Collection Management
# ------------------------------------------------------------------
try:
    collections = client.list_collections()
except APIClientError as exc:
    st.error(f"Cannot reach DocuMind backend: {exc.message}")
    st.stop()

with st.expander(f"Manage Collections ({len(collections)})", expanded=len(collections) == 0):
    c_left, c_right = st.columns([1.35, 1.0])
    with c_left:
        with st.form("create_collection_form", clear_on_submit=True):
            new_col_name = st.text_input("New collection name", placeholder="e.g., AI Research Papers")
            new_col_desc = st.text_input(
                "Description (optional)",
                placeholder="Papers and notes for literature review",
            )
            submitted = st.form_submit_button("Create Collection", type="primary")
            if submitted:
                if not new_col_name.strip():
                    st.warning("Collection name cannot be empty.")
                else:
                    try:
                        created = client.create_collection(new_col_name, new_col_desc)
                        st.success(f"Created collection **{created['name']}**.")
                        st.rerun()
                    except APIClientError as exc:
                        st.error(f"Could not create collection: {exc.message}")

    with c_right:
        if collections:
            render_section_title("Existing Collections")
            for col in collections:
                row_a, row_b = st.columns([3.2, 1.0])
                desc = html.escape(col.get("description") or "No description")
                name_safe = html.escape(col["name"])
                row_a.markdown(
                    f"**{name_safe}**  \n"
                    f"<span style='color:#64748B;font-size:0.81rem;'>{desc}</span>",
                    unsafe_allow_html=True,
                )
                with row_b.popover("Delete", width="stretch"):
                    st.caption(f"Delete **{col['name']}** and all documents/vectors inside?")
                    if st.button(
                        "Confirm Delete",
                        key=f"del_col_{col['collection_id']}",
                        type="primary",
                        width="stretch",
                    ):
                        try:
                            client.delete_collection(col["collection_id"])
                            st.success(f"Deleted collection **{col['name']}**.")
                            st.rerun()
                        except APIClientError as exc:
                            st.error(exc.message)
        else:
            render_empty_state(
                "No collections yet",
                "Create a collection to start organizing and uploading documents.",
            )

if not collections:
    st.stop()

col_name_by_id = {c["collection_id"]: c["name"] for c in collections}
col_id_by_name = {c["name"]: c["collection_id"] for c in collections}

# ------------------------------------------------------------------
# Multi-Document Upload
# ------------------------------------------------------------------
render_section_title("Upload Documents")
with st.container(border=True):
    up_col1, up_col2 = st.columns([1.0, 2.2])
    with up_col1:
        target_col_name = st.selectbox("Target collection", options=list(col_id_by_name.keys()))
        st.caption("Supported formats: PDF (with OCR fallback), DOCX, TXT.")
    with up_col2:
        uploaded_files = st.file_uploader(
            "Select files to ingest",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

    if uploaded_files and st.button(
        f"Upload & Index {len(uploaded_files)} File(s)",
        type="primary",
    ):
        payload_files = [
            (f.name, f.getvalue(), f.type or "application/octet-stream")
            for f in uploaded_files
        ]
        with st.spinner(f"Extracting, chunking, and embedding {len(payload_files)} file(s)..."):
            try:
                result = client.upload_documents(
                    collection_id=col_id_by_name[target_col_name],
                    files=payload_files,
                )
            except APIClientError as exc:
                st.error(f"Upload failed: {exc.message}")
                result = None

        if result:
            if result["uploaded_count"] > 0:
                st.success(f"Ingested {result['uploaded_count']} document(s) successfully.")
            if result["failed_count"] > 0:
                st.warning(f"{result['failed_count']} file(s) failed or were skipped.")
            for item in result.get("results", []):
                if item["status"] == "completed":
                    doc = item.get("document") or {}
                    st.caption(f"Completed: `{item['filename']}` — {doc.get('chunk_count', 0)} chunk(s)")
                    for warn in doc.get("warnings", []):
                        st.warning(f"`{item['filename']}` warning: {warn}")
                else:
                    st.error(f"`{item['filename']}` ({item.get('error_code', 'error')}): {item.get('error')}")
            if result["uploaded_count"] > 0:
                st.rerun()

st.divider()

# ------------------------------------------------------------------
# Search, Filter, Preview & Actions
# ------------------------------------------------------------------
render_section_title("Indexed Documents")
f1, f2, f3, f4 = st.columns([2.1, 1.3, 0.9, 1.0])
with f1:
    search_query = st.text_input("Search by filename", placeholder="Filter documents...")
with f2:
    filter_col_label = st.selectbox("Collection", options=["All collections", *col_id_by_name.keys()])
with f3:
    filter_type = st.selectbox("Type", options=["all", "pdf", "docx", "txt"])
with f4:
    filter_status = st.selectbox("Status", options=["all", "completed", "failed", "processing", "pending"])

try:
    docs = client.list_documents(
        collection_id=None if filter_col_label == "All collections" else col_id_by_name[filter_col_label],
        status=None if filter_status == "all" else filter_status,
    )
except APIClientError as exc:
    st.error(f"Failed to list documents: {exc.message}")
    st.stop()

visible_docs = filter_documents(docs, search_query=search_query, file_type=filter_type)
st.caption(f"Showing {len(visible_docs)} of {len(docs)} document(s)")

if not visible_docs:
    render_empty_state(
        "No matching documents",
        "Adjust your search or filters, or upload a new file above.",
    )
    st.stop()

for doc in visible_docs:
    status_val = str(doc.get("processing_status", "unknown")).lower()
    variant = {
        "completed": "ok",
        "failed": "err",
        "processing": "info",
        "pending": "warn",
    }.get(status_val, "neutral")
    col_label = html.escape(col_name_by_id.get(doc["collection_id"], "Unknown"))
    page_info = f" · {doc['page_count']} pages" if doc.get("page_count") else ""
    filename_safe = html.escape(doc["filename"])
    chunk_count = int(doc.get("chunk_count") or 0)

    with st.container(border=True):
        h_left, h_right = st.columns([3.5, 1.5])
        with h_left:
            st.markdown(
                f'<div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.35rem;">'
                f'<span class="dm-doc-title">{filename_safe}</span>'
                f"{render_status_pill(str(doc['file_type']).upper(), 'info')}"
                f"{render_status_pill(status_val.title(), variant, with_dot=True)}"
                f"</div>"
                f'<div class="dm-doc-meta">'
                f"Collection: {col_label} · {chunk_count} chunks{page_info} · "
                f"{format_bytes(doc.get('size_bytes'))}"
                f"</div>",
                unsafe_allow_html=True,
            )
            if doc.get("error_message"):
                st.error(f"Processing error: {doc['error_message']}")
        with h_right:
            b1, b2 = st.columns(2)
            if b1.button("Reprocess", key=f"reproc_{doc['document_id']}", width="stretch"):
                with st.spinner("Reprocessing document..."):
                    try:
                        client.reprocess_document(doc["document_id"])
                        st.success("Reprocessed.")
                        st.rerun()
                    except APIClientError as exc:
                        st.error(exc.message)
            with b2.popover("Delete", width="stretch"):
                st.caption(f"Remove **{doc['filename']}**, chunks, and vectors?")
                if st.button(
                    "Confirm Delete",
                    key=f"del_{doc['document_id']}",
                    type="primary",
                    width="stretch",
                ):
                    with st.spinner("Removing document, chunks, and vectors..."):
                        try:
                            client.delete_document(doc["document_id"])
                            st.success("Deleted.")
                            st.rerun()
                        except APIClientError as exc:
                            st.error(exc.message)

        with st.expander("Preview Metadata & Extracted Chunks", expanded=False):
            st.caption(
                f"Document ID: `{doc['document_id']}` · "
                f"SHA-256: `{doc['content_hash'][:16]}...`"
            )
            try:
                chunks = client.get_document_chunks(doc["document_id"])
            except APIClientError as exc:
                st.error(f"Could not load chunks: {exc.message}")
                chunks = []
            if not chunks:
                st.caption("No extracted chunks stored for this document.")
            else:
                for chunk in chunks[:10]:
                    loc = format_source_location_display(chunk.get("source_location"))
                    st.markdown(
                        f"**Chunk {chunk['chunk_index'] + 1}** "
                        f"(`{loc}` · {chunk['token_count']} tok / {chunk['total_token_count']} total)"
                    )
                    st.text(chunk["text"][:550] + ("..." if len(chunk["text"]) > 550 else ""))
                if len(chunks) > 10:
                    st.caption(f"Showing first 10 of {len(chunks)} chunks.")
