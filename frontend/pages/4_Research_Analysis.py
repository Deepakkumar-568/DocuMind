"""Research Analysis page — streamed hierarchical summarization and multi-document comparison."""

from __future__ import annotations

import html
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from frontend.components.citations import render_assistant_metadata_and_citations  # noqa: E402
from frontend.components.layout import (  # noqa: E402
    inject_theme,
    render_empty_state,
    render_page_header,
    render_section_title,
    render_sidebar_brand,
    render_status_pill,
    render_telemetry_bar,
)
from frontend.utils.api_client import APIClientError, DocuMindAPIClient  # noqa: E402
from frontend.utils.helpers import format_bytes  # noqa: E402

st.set_page_config(page_title="Research Analysis — DocuMind", page_icon="DM", layout="wide")
inject_theme()

client = DocuMindAPIClient()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("**Performance Tips**")
    st.caption(
        "Use **Auto** (recommended) or **Fast** mode for large PDFs to sample representative chunks "
        "chronologically and keep local Ollama latency and heat low. Select **Thorough** when you need "
        "every chunk summarized."
    )

render_page_header(
    "Research Analysis",
    "Streamed hierarchical summarization and structured multi-document comparison with verifiable citations.",
    eyebrow="Analysis Workspace",
)

try:
    documents = client.list_documents(status="completed")
except APIClientError as exc:
    st.error(f"Cannot reach DocuMind backend: {exc.message}")
    st.stop()

if not documents:
    render_empty_state(
        "No completed documents available",
        "Upload and index PDF, DOCX, or TXT files in Document Library before running research analysis.",
    )
    st.stop()

doc_by_label = {f"{d['filename']} ({d['document_id'][:6]})": d for d in documents}
doc_labels = list(doc_by_label.keys())

MODE_LABELS = {
    "single": "Full Summary",
    "multi": "Cross-Document Synthesis",
    "findings": "Key Findings",
    "methodology": "Methodology",
    "limitations": "Limitations",
    "section": "Specific Section",
}
DETAIL_LABELS = {
    "auto": "Auto (Fast on >25 chunks)",
    "fast": "Fast (Representative sample)",
    "thorough": "Thorough (All chunks)",
}

tab_sum, tab_cmp = st.tabs(["Document Summarization", "Multi-Document Comparison"])

# ------------------------------------------------------------------
# TAB 1: Summarization Workspace
# ------------------------------------------------------------------
with tab_sum:
    cfg_left, cfg_right = st.columns([1.35, 1.0])

    with cfg_left:
        with st.container(border=True):
            render_section_title("1. Select Source Documents")
            selected_sum_labels = st.multiselect(
                "Documents to summarize",
                options=doc_labels,
                default=doc_labels[:1],
                key="sum_docs",
                label_visibility="collapsed",
            )
            if selected_sum_labels:
                sel_docs = [doc_by_label[lbl] for lbl in selected_sum_labels]
                total_sel_chunks = sum(int(d.get("chunk_count") or 0) for d in sel_docs)
                total_sel_pages = sum(int(d.get("page_count") or 0) for d in sel_docs)
                total_sel_bytes = sum(int(d.get("size_bytes") or 0) for d in sel_docs)
                meta_pills = [
                    render_status_pill(f"{len(sel_docs)} doc(s)", "info"),
                    render_status_pill(f"{total_sel_chunks} chunks", "neutral"),
                ]
                if total_sel_pages:
                    meta_pills.append(render_status_pill(f"{total_sel_pages} pages", "neutral"))
                meta_pills.append(render_status_pill(format_bytes(total_sel_bytes), "neutral"))
                if total_sel_chunks > 25:
                    meta_pills.append(render_status_pill("Large doc — Auto uses Fast mode", "warn"))
                st.markdown(
                    f'<div class="dm-pill-row" style="margin-top:0.35rem;">{"".join(meta_pills)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Choose one or more completed documents above.")

    with cfg_right:
        with st.container(border=True):
            render_section_title("2. Analysis Settings")
            mode = st.selectbox(
                "Focus mode",
                options=list(MODE_LABELS.keys()),
                format_func=lambda m: MODE_LABELS[m],
                key="sum_mode",
            )
            detail_level = st.selectbox(
                "Summary depth",
                options=list(DETAIL_LABELS.keys()),
                format_func=lambda d: DETAIL_LABELS[d],
                key="sum_detail_level",
                disabled=(mode == "section"),
                help="Controls whether large documents (>25 chunks) use representative sampling or full map-reduce.",
            )
            section_heading = st.text_input(
                "Section heading",
                placeholder="e.g., Positional Encoding",
                disabled=(mode != "section"),
                key="sum_section_heading",
            )

    run_sum = st.button(
        "Generate Summary",
        type="primary",
        disabled=len(selected_sum_labels) == 0 or (mode == "section" and not section_heading.strip()),
        key="btn_generate_summary",
    )

    if run_sum:
        doc_ids = [doc_by_label[lbl]["document_id"] for lbl in selected_sum_labels]
        effective_detail = "thorough" if mode == "section" else detail_level
        res = None
        stream_error: str | None = None
        t0 = time.perf_counter()

        with st.status("Preparing summarization pipeline...", expanded=True) as status_box:
            progress_bar = st.progress(0.0)
            step_caption = st.empty()
            try:
                for event in client.summarize_documents_stream(
                    document_ids=doc_ids,
                    mode=mode,
                    section_heading=section_heading if mode == "section" else None,
                    detail_level=effective_detail,
                ):
                    etype = event.get("event")
                    elapsed = time.perf_counter() - t0
                    if etype == "plan":
                        used = str(event.get("detail_level", effective_detail)).title()
                        summarized = int(event.get("chunks_summarized", 0))
                        total = int(event.get("total_chunks", 0))
                        batches = int(event.get("total_batches", 0))
                        status_box.update(
                            label=f"Summarizing ({used} mode · {summarized}/{total} chunks in {batches} batch(es))...",
                            state="running",
                        )
                        step_caption.caption(
                            f"Plan: {summarized} of {total} chunk(s) grouped into {batches} tokenizer-budgeted batch(es)."
                        )
                    elif etype == "batch":
                        idx = int(event.get("batch", 0))
                        total_b = max(int(event.get("total_batches", 1)), 1)
                        pct = min(0.8 * (idx / total_b), 0.8)
                        progress_bar.progress(pct)
                        p_tok = int(event.get("prompt_tokens", 0))
                        c_tok = int(event.get("completion_tokens", 0))
                        lat_s = float(event.get("elapsed_ms", 0.0)) / 1000.0
                        status_box.update(
                            label=f"Summarizing batch {idx}/{total_b} ({elapsed:.1f}s elapsed)...",
                            state="running",
                        )
                        step_caption.caption(
                            f"Completed batch {idx}/{total_b} in {lat_s:.2f}s "
                            f"({p_tok} prompt tok → {c_tok} out tok)"
                        )
                    elif etype == "reduce":
                        rnd = int(event.get("round", 1))
                        is_final = bool(event.get("final", False))
                        progress_bar.progress(0.96 if is_final else min(0.82 + 0.04 * rnd, 0.94))
                        stage_label = "Finalizing summary" if is_final else f"Intermediate merge round {rnd}"
                        status_box.update(
                            label=f"{stage_label} ({elapsed:.1f}s elapsed)...",
                            state="running",
                        )
                        step_caption.caption(
                            f"Tree-reduce round {rnd} ({'final synthesis' if is_final else 'condensing partial notes'})..."
                        )
                    elif etype == "done":
                        res = event.get("result")
                        progress_bar.progress(1.0)
                        status_box.update(
                            label=f"Summary complete in {time.perf_counter() - t0:.1f}s",
                            state="complete",
                            expanded=False,
                        )
                    elif etype == "error":
                        stream_error = f"{event.get('code', 'error')}: {event.get('message', 'Unknown error')}"
                        status_box.update(label="Summarization failed", state="error", expanded=True)
            except APIClientError as exc:
                stream_error = f"{exc.error_code}: {exc.message}"
                status_box.update(label="Summarization failed", state="error", expanded=True)

        if stream_error:
            st.error(f"Summarization failed ({stream_error})")
        elif res:
            st.session_state["last_summary_result"] = res

    res = st.session_state.get("last_summary_result")
    if res and not run_sum:
        st.caption("Showing most recent summary result:")

    if res:
        st.divider()
        render_section_title("Generated Summary")
        render_telemetry_bar(
            [
                ("Mode", MODE_LABELS.get(res.get("mode", ""), str(res.get("mode", "")))),
                ("Depth", str(res.get("detail_level_used", "thorough")).title()),
                ("Chunks", f"{res.get('chunks_summarized', 0)}/{res.get('total_chunks', 0)}"),
                ("Batches", str(res.get("batches_processed", 0))),
                ("Reduce Rounds", str(res.get("reduce_rounds", 0))),
                ("Tokens", f"{res.get('prompt_tokens', 0):,} in / {res.get('completion_tokens', 0):,} out"),
                ("Duration", f"{float(res.get('generation_latency_ms', 0.0)) / 1000.0:.2f}s"),
            ]
        )
        with st.container(border=True):
            st.markdown(str(res["summary"]))
        render_assistant_metadata_and_citations(res, key_prefix="sum", expanded=True)


# ------------------------------------------------------------------
# TAB 2: Multi-Document Comparison Workspace
# ------------------------------------------------------------------
with tab_cmp:
    c_left, c_right = st.columns([1.2, 1.2])
    default_dims = [
        "Research Objectives",
        "Methodologies",
        "Algorithms",
        "Datasets",
        "Evaluation Metrics",
        "Results",
        "Findings",
        "Limitations",
    ]
    with c_left:
        with st.container(border=True):
            render_section_title("1. Select 2+ Documents")
            selected_cmp_labels = st.multiselect(
                "Documents to compare",
                options=doc_labels,
                default=doc_labels[:2] if len(doc_labels) >= 2 else doc_labels,
                key="cmp_docs",
                label_visibility="collapsed",
            )
            if len(selected_cmp_labels) < 2:
                st.caption("Select at least two completed documents to enable comparison.")
    with c_right:
        with st.container(border=True):
            render_section_title("2. Comparison Dimensions")
            selected_dims = st.multiselect(
                "Dimensions",
                options=default_dims,
                default=["Research Objectives", "Methodologies", "Evaluation Metrics", "Limitations"],
                key="cmp_dims",
                label_visibility="collapsed",
            )
            st.caption("Each selected dimension is analyzed independently per document with citations.")

    run_cmp = st.button(
        "Compare Documents",
        type="primary",
        disabled=len(selected_cmp_labels) < 2 or len(selected_dims) == 0,
        key="btn_compare_docs",
    )

    if run_cmp:
        with st.spinner(
            f"Comparing {len(selected_cmp_labels)} documents across {len(selected_dims)} dimension(s)..."
        ):
            try:
                cmp_res = client.compare_documents(
                    document_ids=[doc_by_label[lbl]["document_id"] for lbl in selected_cmp_labels],
                    dimensions=selected_dims,
                )
                st.session_state["last_compare_result"] = cmp_res
            except APIClientError as exc:
                st.error(f"Comparison failed ({exc.error_code}): {exc.message}")

    cmp_res = st.session_state.get("last_compare_result")
    if cmp_res:
        st.divider()
        render_section_title("Comparison Matrix")
        render_telemetry_bar(
            [
                ("Documents", str(len(cmp_res.get("document_names", [])))),
                ("Dimensions", str(len(cmp_res.get("comparison_table", [])))),
                ("Model", str(cmp_res.get("model_name", ""))),
                ("Duration", f"{float(cmp_res.get('generation_latency_ms', 0.0)) / 1000.0:.2f}s"),
            ]
        )
        table_rows = []
        for row in cmp_res["comparison_table"]:
            item = {"Dimension": row["dimension"]}
            item.update(row["values"])
            table_rows.append(item)
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

        with st.expander("Verifiable Citations by Dimension", expanded=False):
            for row in cmp_res["comparison_table"]:
                st.markdown(f"**{row['dimension']}**")
                for doc_name, cites in row["citations_by_document"].items():
                    if cites:
                        locs = " · ".join(
                            f"[{c['source_label']}] {c['location_text']}" for c in cites
                        )
                        st.markdown(
                            f"<div style='font-size:0.84rem;color:#334155;margin-left:0.6rem;margin-bottom:0.25rem;'>"
                            f"<strong>{html.escape(doc_name)}:</strong> {html.escape(locs)}</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"<div style='font-size:0.82rem;color:#64748B;margin-left:0.6rem;margin-bottom:0.25rem;'>"
                            f"<strong>{html.escape(doc_name)}:</strong> Not specified / no citation.</div>",
                            unsafe_allow_html=True,
                        )
