"""AI Research Chat page — multi-document selection, history, safety banners, and Citation Viewer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from frontend.components.citations import render_assistant_metadata_and_citations  # noqa: E402
from frontend.components.layout import (  # noqa: E402
    inject_theme,
    render_empty_state,
    render_page_header,
    render_sidebar_brand,
    render_status_pill,
)
from frontend.utils.api_client import APIClientError, DocuMindAPIClient  # noqa: E402

st.set_page_config(page_title="AI Research Chat — DocuMind", page_icon="DM", layout="wide")
inject_theme()

client = DocuMindAPIClient()

if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = None
if "last_turn_meta" not in st.session_state:
    st.session_state.last_turn_meta = {}

render_page_header(
    "AI Research Chat",
    "Ask grounded questions across your documents with validated source-specific citations and safety safeguards.",
    eyebrow="Research Assistant",
)

# Load sidebar filters & conversations from FastAPI.
try:
    collections = client.list_collections()
    documents = client.list_documents(status="completed")
    conversations = client.list_conversations()
except APIClientError as exc:
    st.error(f"Cannot reach DocuMind backend: {exc.message}")
    st.stop()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("**Search Scope**")
    col_options = {"All collections": None, **{c["name"]: c["collection_id"] for c in collections}}
    selected_col_label = st.selectbox("Collection", options=list(col_options.keys()))
    selected_col_id = col_options[selected_col_label]

    scoped_docs = (
        [d for d in documents if d["collection_id"] == selected_col_id]
        if selected_col_id
        else documents
    )
    doc_label_map = {f"{d['filename']} ({d['document_id'][:6]})": d["document_id"] for d in scoped_docs}
    selected_doc_labels = st.multiselect(
        "Specific documents (optional)",
        options=list(doc_label_map.keys()),
        help="Leave empty to search all completed documents in the selected collection.",
    )
    selected_doc_ids = [doc_label_map[lbl] for lbl in selected_doc_labels] or None

    top_k = st.slider("Retrieved passages (top-K)", min_value=1, max_value=10, value=5)

    st.divider()
    st.markdown("**Conversations**")
    if st.button("New Conversation", width="stretch", type="primary"):
        st.session_state.active_conversation_id = None
        st.rerun()

    if conversations:
        conv_labels = {
            f"{c['title'][:36]} ({c['conversation_id'][:5]})": c["conversation_id"]
            for c in conversations
        }
        ids_list = list(conv_labels.values())
        current_idx = (
            ids_list.index(st.session_state.active_conversation_id)
            if st.session_state.active_conversation_id in ids_list
            else 0
        )
        chosen_label = st.selectbox(
            "History",
            options=list(conv_labels.keys()),
            index=current_idx if st.session_state.active_conversation_id else None,
            placeholder="Select a saved thread...",
        )
        if chosen_label:
            st.session_state.active_conversation_id = conv_labels[chosen_label]

        if st.session_state.active_conversation_id:
            act_a, act_b = st.columns(2)
            if act_a.button("Clear", width="stretch"):
                try:
                    client.clear_conversation_messages(st.session_state.active_conversation_id)
                    st.rerun()
                except APIClientError as exc:
                    st.error(exc.message)
            if act_b.button("Delete", width="stretch"):
                try:
                    client.delete_conversation(st.session_state.active_conversation_id)
                    st.session_state.active_conversation_id = None
                    st.rerun()
                except APIClientError as exc:
                    st.error(exc.message)
    else:
        st.caption("No saved conversations yet.")

if not documents:
    render_empty_state(
        "No completed documents available",
        "Upload and index PDF, DOCX, or TXT files in Document Library before starting a research chat.",
    )
    st.stop()

# Compact active scope indicator bar.
scope_desc = (
    f"{len(selected_doc_ids)} selected doc(s)"
    if selected_doc_ids
    else f"All {len(scoped_docs)} doc(s) in {selected_col_label}"
)
st.markdown(
    '<div class="dm-pill-row">'
    + render_status_pill(f"Scope: {scope_desc}", "info")
    + render_status_pill(f"top-K: {top_k}", "neutral")
    + "</div>",
    unsafe_allow_html=True,
)

# Render active conversation history.
active_conv_id = st.session_state.active_conversation_id
messages: list[dict] = []
if active_conv_id:
    try:
        conv_detail = client.get_conversation(active_conv_id)
        messages = conv_detail.get("messages", [])
    except APIClientError as exc:
        st.warning(f"Could not load conversation history: {exc.message}")
        st.session_state.active_conversation_id = None

if not messages:
    render_empty_state(
        "Start a grounded research conversation",
        "Every answer is generated strictly from retrieved passages with inline [S1] markers backed by "
        "verified PDF pages or DOCX/TXT paragraphs and line ranges.",
    )

for msg in messages:
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        st.markdown(msg.get("content", ""))
        if role == "assistant":
            enriched = {**msg, **st.session_state.last_turn_meta.get(msg.get("message_id"), {})}
            render_assistant_metadata_and_citations(
                enriched,
                key_prefix=str(msg.get("message_id", "hist")),
            )

# Handle new question.
question = st.chat_input("Ask a question about your documents...")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant passages and generating grounded answer..."):
            try:
                response = client.ask_chat(
                    question=question,
                    conversation_id=st.session_state.active_conversation_id,
                    collection_id=selected_col_id,
                    document_ids=selected_doc_ids,
                    top_k=top_k,
                )
            except APIClientError as exc:
                st.error(f"Could not generate answer ({exc.error_code}): {exc.message}")
                st.stop()

        st.session_state.active_conversation_id = response["conversation_id"]
        st.session_state.last_turn_meta[response["message_id"]] = {
            "safety_flagged": response.get("safety_flagged", False),
            "safety_reasons": response.get("safety_reasons", []),
            "invalid_citations": response.get("invalid_citations", []),
            "retrieval_latency_ms": response.get("retrieval_latency_ms"),
            "generation_latency_ms": response.get("generation_latency_ms"),
        }
        st.markdown(response["answer"])
        render_assistant_metadata_and_citations(response, key_prefix=response["message_id"])
