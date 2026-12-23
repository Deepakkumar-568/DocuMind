"""Citation Viewer and evidence-status rendering components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from frontend.components.layout import render_status_pill
from frontend.utils.helpers import (
    build_trusted_citations,
    format_source_location_display,
)


def render_assistant_metadata_and_citations(
    message: dict[str, Any],
    *,
    key_prefix: str = "msg",
    expanded: bool = False,
) -> None:
    """Render evidence badge, safety alerts, invalid-citation warnings, and validated citations."""
    evidence_status = str(message.get("evidence_status") or "").lower()
    safety_flagged = bool(message.get("safety_flagged"))
    safety_reasons = list(message.get("safety_reasons") or [])
    invalid_citations = list(message.get("invalid_citations") or [])
    model_name = message.get("model_name")

    if safety_flagged:
        reason_text = ", ".join(html.escape(str(r)) for r in safety_reasons) or "policy check"
        st.markdown(
            '<div class="dm-safety-box"><strong>Safety Safeguard Triggered</strong> — '
            "This response was blocked to prevent potential instruction hijacking from untrusted "
            f"document content (<code>{reason_text}</code>). No citations are displayed.</div>",
            unsafe_allow_html=True,
        )
        return

    badges: list[str] = []
    if evidence_status == "supported":
        badges.append(render_status_pill("Supported", "ok", with_dot=True))
    elif evidence_status == "partial":
        badges.append(render_status_pill("Partial Evidence", "warn", with_dot=True))
    elif evidence_status == "insufficient":
        badges.append(render_status_pill("Insufficient Evidence", "err", with_dot=True))

    if model_name:
        badges.append(render_status_pill(str(model_name), "info"))

    ret_ms = message.get("retrieval_latency_ms")
    gen_ms = message.get("generation_latency_ms")
    if ret_ms is not None or gen_ms is not None:
        timing_parts = []
        if ret_ms is not None:
            timing_parts.append(f"retrieval {float(ret_ms):.0f} ms")
        if gen_ms is not None:
            timing_parts.append(f"generation {float(gen_ms) / 1000.0:.2f} s" if float(gen_ms) >= 1000 else f"generation {float(gen_ms):.0f} ms")
        badges.append(render_status_pill(" · ".join(timing_parts), "neutral"))

    if badges:
        st.markdown(
            f'<div class="dm-pill-row">{"".join(badges)}</div>',
            unsafe_allow_html=True,
        )

    if invalid_citations:
        bad_labels = ", ".join(html.escape(str(lbl)) for lbl in invalid_citations)
        st.warning(
            f"Unvalidated citation marker(s) were removed and are not displayed as sources: {bad_labels}"
        )

    trusted = build_trusted_citations(message)
    if trusted:
        with st.expander(f"Verified Sources ({len(trusted)})", expanded=expanded):
            for idx, cite in enumerate(trusted, start=1):
                label = html.escape(str(cite.get("source_label", f"S{idx}")))
                doc_name = html.escape(str(cite.get("document_name", "Unknown document")))
                loc = cite.get("location_text") or format_source_location_display(
                    cite.get("source_location")
                )
                loc_safe = html.escape(str(loc))
                score = cite.get("score")
                meta_parts = [loc_safe]
                if score is not None:
                    meta_parts.append(f"sim {float(score):.3f}")
                meta_html = " · ".join(meta_parts)
                snippet = html.escape(str(cite.get("snippet", "")))
                st.markdown(
                    f'<div class="dm-cite-card">'
                    f'<div class="dm-cite-head">'
                    f'<div class="dm-cite-title"><span class="dm-cite-label">{label}</span>{doc_name}</div>'
                    f'<div class="dm-cite-meta">{meta_html}</div>'
                    f"</div>"
                    f'<div class="dm-cite-snippet">{snippet}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
    elif evidence_status == "insufficient":
        st.caption("No supporting passages cited because the selected documents lacked sufficient evidence.")
