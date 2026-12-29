"""Shared design system, CSS theme, and navigation helpers for DocuMind."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

CUSTOM_CSS = """
<style>
  :root {
    --dm-bg: #FFFFFF;
    --dm-surface: #F8FAFC;
    --dm-surface-muted: #F1F5F9;
    --dm-border: #E2E8F0;
    --dm-border-strong: #CBD5E1;
    --dm-text: #0F172A;
    --dm-text-body: #334155;
    --dm-text-muted: #64748B;
    --dm-accent: #1D4ED8;
    --dm-accent-hover: #1E40AF;
    --dm-accent-soft: #EFF6FF;
    --dm-accent-border: #BFDBFE;
    --dm-ok-bg: #F0FDF4;
    --dm-ok-text: #15803D;
    --dm-ok-border: #BBF7D0;
    --dm-warn-bg: #FFFBEB;
    --dm-warn-text: #B45309;
    --dm-warn-border: #FDE68A;
    --dm-err-bg: #FEF2F2;
    --dm-err-text: #B91C1C;
    --dm-err-border: #FECACA;
    --dm-font: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --dm-mono: "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;
  }

  html, body, [class*="css"] {
    font-family: var(--dm-font);
    color: var(--dm-text);
  }

  .stApp {
    background-color: var(--dm-bg);
  }

  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
  }

  /* Sidebar chrome */
  section[data-testid="stSidebar"] {
    background-color: var(--dm-surface);
    border-right: 1px solid var(--dm-border);
  }
  section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1rem;
  }
  section[data-testid="stSidebarNav"] ul {
    padding-top: 0.25rem;
  }
  section[data-testid="stSidebarNav"] a {
    border-radius: 7px;
    padding: 0.42rem 0.7rem;
    margin: 0.1rem 0.5rem;
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--dm-text-body);
  }
  section[data-testid="stSidebarNav"] a:hover {
    background-color: var(--dm-surface-muted);
    color: var(--dm-text);
  }
  section[data-testid="stSidebarNav"] a[aria-current="page"] {
    background-color: var(--dm-accent-soft);
    color: var(--dm-accent);
    font-weight: 600;
  }
  a[data-testid="stPageLink-NavLink"] {
    border-radius: 7px;
    padding: 0.42rem 0.65rem;
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--dm-text-body);
    text-decoration: none;
  }
  a[data-testid="stPageLink-NavLink"]:hover {
    background-color: var(--dm-surface-muted);
    color: var(--dm-text);
  }
  a[data-testid="stPageLink-NavLink"][aria-current="page"] {
    background-color: var(--dm-accent-soft);
    color: var(--dm-accent);
    font-weight: 600;
  }

  /* Brand mark inside sidebar */
  .dm-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.25rem 0.25rem 0.85rem 0.25rem;
    border-bottom: 1px solid var(--dm-border);
    margin-bottom: 0.85rem;
  }
  .dm-brand-mark {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: var(--dm-accent);
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .dm-brand-name {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--dm-text);
    line-height: 1.2;
    letter-spacing: -0.02em;
  }
  .dm-brand-sub {
    font-size: 0.73rem;
    color: var(--dm-text-muted);
    line-height: 1.2;
  }

  /* Page Header */
  .dm-header-wrap {
    margin-bottom: 1.15rem;
    padding-bottom: 0.85rem;
    border-bottom: 1px solid var(--dm-border);
  }
  .dm-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--dm-accent);
    margin-bottom: 0.2rem;
  }
  .dm-header {
    font-size: 1.62rem;
    font-weight: 700;
    color: var(--dm-text);
    margin: 0;
    letter-spacing: -0.025em;
    line-height: 1.25;
  }
  .dm-subtitle {
    font-size: 0.91rem;
    color: var(--dm-text-muted);
    margin-top: 0.28rem;
    line-height: 1.45;
  }

  /* Section titles */
  .dm-section-title {
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--dm-text);
    letter-spacing: -0.01em;
    margin: 0.15rem 0 0.55rem 0;
  }

  /* KPI tile */
  .dm-kpi {
    background: var(--dm-bg);
    border: 1px solid var(--dm-border);
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
  }
  .dm-kpi-label {
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--dm-text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.3rem;
  }
  .dm-kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--dm-text);
    letter-spacing: -0.03em;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }
  .dm-kpi-hint {
    font-size: 0.75rem;
    color: var(--dm-text-muted);
    margin-top: 0.2rem;
  }

  /* Subtle surface panels & empty states */
  .dm-panel {
    background: var(--dm-surface);
    border: 1px solid var(--dm-border);
    border-radius: 10px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.85rem;
  }
  .dm-empty {
    background: var(--dm-surface);
    border: 1px dashed var(--dm-border-strong);
    border-radius: 10px;
    padding: 1.4rem 1.25rem;
    text-align: center;
    color: var(--dm-text-muted);
    margin: 0.75rem 0;
  }
  .dm-empty-title {
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--dm-text);
    margin-bottom: 0.25rem;
  }
  .dm-empty-body {
    font-size: 0.86rem;
    color: var(--dm-text-muted);
    line-height: 1.5;
  }

  /* Readable summary output block */
  .dm-prose-box {
    background: var(--dm-bg);
    border: 1px solid var(--dm-border);
    border-radius: 10px;
    padding: 1.15rem 1.35rem;
    line-height: 1.65;
    color: var(--dm-text-body);
    margin-top: 0.35rem;
    margin-bottom: 0.75rem;
  }

  /* Telemetry bar */
  .dm-telemetry {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 1.1rem;
    align-items: center;
    background: var(--dm-surface);
    border: 1px solid var(--dm-border);
    border-radius: 8px;
    padding: 0.55rem 0.9rem;
    font-size: 0.79rem;
    color: var(--dm-text-muted);
    margin-bottom: 0.75rem;
    font-variant-numeric: tabular-nums;
  }
  .dm-telemetry strong {
    color: var(--dm-text);
    font-weight: 600;
  }

  /* Pills & status badges */
  .dm-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
    margin-bottom: 0.55rem;
  }
  .dm-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 500;
    line-height: 1.35;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .dm-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
  }
  .dm-badge-ok { background: var(--dm-ok-bg); color: var(--dm-ok-text); border-color: var(--dm-ok-border); }
  .dm-badge-ok .dm-dot { background: #16A34A; }
  .dm-badge-warn { background: var(--dm-warn-bg); color: var(--dm-warn-text); border-color: var(--dm-warn-border); }
  .dm-badge-warn .dm-dot { background: #D97706; }
  .dm-badge-err { background: var(--dm-err-bg); color: var(--dm-err-text); border-color: var(--dm-err-border); }
  .dm-badge-err .dm-dot { background: #DC2626; }
  .dm-badge-info { background: var(--dm-accent-soft); color: var(--dm-accent); border-color: var(--dm-accent-border); }
  .dm-badge-info .dm-dot { background: var(--dm-accent); }
  .dm-badge-neutral { background: var(--dm-surface-muted); color: var(--dm-text-body); border-color: var(--dm-border); }
  .dm-badge-neutral .dm-dot { background: #64748B; }

  /* Safety warning banner */
  .dm-safety-box {
    background: var(--dm-err-bg);
    border: 1px solid var(--dm-err-border);
    border-left: 3px solid #DC2626;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    color: #7F1D1D;
    font-size: 0.87rem;
    line-height: 1.5;
    margin: 0.4rem 0 0.6rem 0;
  }

  /* Citation cards */
  .dm-cite-card {
    background: var(--dm-bg);
    border: 1px solid var(--dm-border);
    border-left: 3px solid var(--dm-accent);
    border-radius: 7px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
    line-height: 1.5;
  }
  .dm-cite-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.4rem;
    margin-bottom: 0.28rem;
  }
  .dm-cite-title {
    font-weight: 600;
    color: var(--dm-text);
  }
  .dm-cite-label {
    font-family: var(--dm-mono);
    font-size: 0.74rem;
    font-weight: 600;
    background: var(--dm-accent-soft);
    color: var(--dm-accent);
    border: 1px solid var(--dm-accent-border);
    padding: 0.08rem 0.4rem;
    border-radius: 4px;
    margin-right: 0.4rem;
  }
  .dm-cite-meta {
    font-size: 0.77rem;
    color: var(--dm-text-muted);
    font-family: var(--dm-mono);
  }
  .dm-cite-snippet {
    color: var(--dm-text-body);
    font-size: 0.83rem;
  }

  /* Document row metadata */
  .dm-doc-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--dm-text);
    margin-right: 0.45rem;
  }
  .dm-doc-meta {
    font-size: 0.81rem;
    color: var(--dm-text-muted);
    margin-top: 0.25rem;
  }

  /* Buttons, tabs, inputs polish */
  .stButton > button {
    border-radius: 7px;
    font-weight: 500;
    font-size: 0.86rem;
    padding: 0.4rem 0.9rem;
    border: 1px solid var(--dm-border-strong);
  }
  .stButton > button[kind="primary"] {
    background-color: var(--dm-accent);
    border-color: var(--dm-accent);
    color: #FFFFFF;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: var(--dm-accent-hover);
    border-color: var(--dm-accent-hover);
  }
  button[data-baseweb="tab"] {
    font-size: 0.88rem;
    font-weight: 500;
    padding-bottom: 0.55rem;
  }
  div[data-testid="stExpander"] {
    border: 1px solid var(--dm-border);
    border-radius: 8px;
    background: var(--dm-bg);
  }
  div[data-testid="stChatMessage"] {
    border: 1px solid var(--dm-border);
    border-radius: 10px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.65rem;
    background: var(--dm-bg);
  }
  div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: var(--dm-surface);
  }
  div[data-testid="stDataFrame"] {
    border: 1px solid var(--dm-border);
    border-radius: 8px;
    overflow: hidden;
  }
  hr {
    margin: 1.25rem 0;
    border-color: var(--dm-border);
  }

  /* Hide noisy Streamlit deploy button/menu chrome subtly */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  .stDeployButton { display: none; }
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_brand(*, subtitle: str = "Document Intelligence") -> None:
    st.markdown(
        f'<div class="dm-brand">'
        f'<div class="dm-brand-mark">DM</div>'
        f'<div><div class="dm-brand-name">DocuMind</div>'
        f'<div class="dm-brand-sub">{html.escape(subtitle)}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.page_link("app.py", label="Dashboard")
    st.page_link("pages/1_Document_Library.py", label="Document Library")
    st.page_link("pages/2_AI_Research_Chat.py", label="AI Research Chat")
    st.page_link("pages/4_Research_Analysis.py", label="Research Analysis")
    st.page_link("pages/3_Evaluation_Center.py", label="Evaluation Center")
    st.divider()


def render_page_header(title: str, subtitle: str, *, eyebrow: str | None = None) -> None:
    eyebrow_html = (
        f'<div class="dm-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    )
    st.markdown(
        f'<div class="dm-header-wrap">'
        f"{eyebrow_html}"
        f'<h1 class="dm-header">{html.escape(title)}</h1>'
        f'<div class="dm-subtitle">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    st.markdown(f'<div class="dm-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_status_pill(label: str, variant: str = "neutral", *, with_dot: bool = False) -> str:
    cls = {
        "ok": "dm-badge-ok",
        "warn": "dm-badge-warn",
        "err": "dm-badge-err",
        "info": "dm-badge-info",
    }.get(variant, "dm-badge-neutral")
    dot = '<span class="dm-dot"></span>' if with_dot else ""
    return f'<span class="dm-badge {cls}">{dot}{html.escape(label)}</span>'


def render_kpi_card(label: str, value: Any, hint: str | None = None) -> None:
    hint_html = f'<div class="dm-kpi-hint">{html.escape(hint)}</div>' if hint else ""
    st.markdown(
        f'<div class="dm-kpi">'
        f'<div class="dm-kpi-label">{html.escape(label)}</div>'
        f'<div class="dm-kpi-value">{html.escape(str(value))}</div>'
        f"{hint_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="dm-empty">'
        f'<div class="dm-empty-title">{html.escape(title)}</div>'
        f'<div class="dm-empty-body">{html.escape(body)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_telemetry_bar(items: list[tuple[str, str]]) -> None:
    parts = [
        f"<span><strong>{html.escape(k)}:</strong> {html.escape(v)}</span>"
        for k, v in items
    ]
    st.markdown(f'<div class="dm-telemetry">{"".join(parts)}</div>', unsafe_allow_html=True)
