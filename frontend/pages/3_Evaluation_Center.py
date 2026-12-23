"""Evaluation Center — displays verified saved JSON artifacts from Phases 3, 4, 6, and 7."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from frontend.components.layout import (  # noqa: E402
    inject_theme,
    render_kpi_card,
    render_page_header,
    render_section_title,
    render_sidebar_brand,
    render_telemetry_bar,
)
from frontend.utils.helpers import load_eval_artifact  # noqa: E402

st.set_page_config(page_title="Evaluation Center — DocuMind", page_icon="DM", layout="wide")
inject_theme()

with st.sidebar:
    render_sidebar_brand()
    st.caption(
        "Read-only view backed strictly by saved JSON artifacts in `evaluation/results/`. "
        "No metrics are estimated or generated at display time."
    )

render_page_header(
    "Evaluation Center",
    "Verified retrieval comparisons, generation faithfulness metrics, stage latencies, and prompt-injection safety results.",
    eyebrow="Benchmarks",
)

tab_ret, tab_gen, tab_lat, tab_sec = st.tabs(
    ["Retrieval Experiments", "Generation & Judges", "Stage Latency", "Safety Evaluation"]
)

with tab_ret:
    ret_files = [
        ("E1 — Dense (bge-small)", "e1_dense_bge_small.json"),
        ("BM25 Lexical", "p6_bm25_lexical.json"),
        ("E3 — Hybrid RRF", "e3_hybrid_rrf.json"),
        ("E4 — Hybrid + Rerank", "e4_hybrid_rerank.json"),
        ("E5 — Tuned Hybrid", "e5_tuned_hybrid.json"),
    ]
    comp_rows = []
    e1 = None
    for label, fname in ret_files:
        data = load_eval_artifact(fname)
        if not data:
            continue
        if fname == "e1_dense_bge_small.json":
            e1 = data
        s = data["metrics"]["summary"]
        comp_rows.append(
            {
                "Experiment": label,
                "Strategy": data["config"].get("strategy", "dense"),
                "Doc Recall@5": round(float(s["doc_recall_at_k"]["@5"]), 4),
                "Passage Recall@5": round(float(s["passage_recall_at_k"]["@5"]), 4),
                "Passage P@5": round(float(s["passage_precision_at_k"]["@5"]), 4),
                "MRR": round(float(s["mrr"]), 4),
                "Avg Latency (ms)": round(float(s["avg_retrieval_latency_ms"]), 2),
            }
        )

    if not comp_rows:
        st.warning("No retrieval experiment JSON files found in `evaluation/results/`.")
    else:
        render_section_title("Cross-Strategy Retrieval Comparison")
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
        st.caption(
            "All strategies evaluated on the same 36-question dataset (`v1.0.0`): "
            "30 answerable questions scored for Recall/Precision/MRR; 6 unanswerable questions tracked separately."
        )

    if e1:
        st.divider()
        cfg = e1["config"]
        summary = e1["metrics"]["summary"]
        render_section_title("E1 Baseline Breakdown by Category")
        render_telemetry_bar(
            [
                ("Embedding", f"{cfg['embedding_model']} ({cfg['embedding_dim']}d)"),
                ("Device", str(cfg["device"])),
                ("Dataset", f"v{cfg['dataset_version']}"),
                ("Answerable", str(summary["answerable_questions"])),
                ("Unanswerable", str(summary["unanswerable_questions"])),
            ]
        )
        cat_rows = [
            {
                "Category": cat,
                "Count": vals["count"],
                "Doc Recall@5": vals["doc_recall@5"],
                "Passage Recall@5": vals["passage_recall@5"],
                "MRR": vals["mrr"],
            }
            for cat, vals in e1["metrics"]["by_category"].items()
        ]
        st.dataframe(pd.DataFrame(cat_rows), hide_index=True, width="stretch")

with tab_gen:
    p7 = load_eval_artifact("phase7_full_eval.json")
    p4 = load_eval_artifact("phase4_ollama_eval.json")
    if p7:
        gen = p7["summary"]["generation"]
        un = p7["summary"]["unanswerable"]
        render_section_title("Phase 7 Automated Evaluation Summary")
        render_telemetry_bar(
            [
                ("LLM", str(p7["models"]["llm_model"])),
                ("Digest", f"{str(p7['models']['llm_digest'])[:12]}..."),
                ("Embedding", str(p7["models"]["embedding_model"])),
                ("Judge OK", f"{gen['judge_ok_count']}/{p7['summary']['answerable_count']}"),
                ("Ragas", str(p7["ragas_compatibility"]["status"])),
            ]
        )
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            render_kpi_card("Heuristic Faithfulness", f"{gen['heuristic_faithfulness']:.3f}", "Token overlap grounding")
        with g2:
            render_kpi_card("Judge Faithfulness", f"{gen['llm_judge_faithfulness']:.3f}", f"{gen['judge_parse_errors']} parse error(s)")
        with g3:
            render_kpi_card("Answer Relevancy", f"{gen['embedding_answer_relevancy']:.3f}", "Embedding cosine sim")
        with g4:
            render_kpi_card("Unanswerable Abstained", f"{un['abstained']}/{un['count']}", f"{un['false_citations_count']} false citations")
        st.write("")

    if p4:
        s = p4["summary"]
        render_section_title("Phase 4 Live Ollama Evaluation by Category")
        cat_rows = [
            {
                "Category": cat,
                "Count": vals["count"],
                "Supported": vals["supported"],
                "Insufficient": vals["insufficient"],
                "With Valid Cite": vals["with_valid_citations"],
                "Invalid Cites": vals["invalid_citations"],
                "Avg Gen Latency (ms)": vals["avg_generation_latency_ms"],
            }
            for cat, vals in p4["by_category"].items()
        ]
        st.dataframe(pd.DataFrame(cat_rows), hide_index=True, width="stretch")
    elif not p7:
        st.warning("No generation evaluation reports found in `evaluation/results/`.")

with tab_lat:
    lat = load_eval_artifact("phase7_latency_benchmark.json")
    if not lat:
        st.warning("No latency benchmark found at `evaluation/results/phase7_latency_benchmark.json`.")
    else:
        env = lat["environment"]
        tp = lat["throughput"]
        render_telemetry_bar(
            [
                ("Hardware", f"{env['cpu']} · {env['memory_gb']:.0f} GB RAM"),
                ("OS", str(env["os"])),
                ("LLM", str(lat["models"]["llm_model"])),
                ("Mean Prompt Tok", f"{tp['mean_prompt_tokens']:.1f}"),
                ("Mean Out Tok", f"{tp['mean_completion_tokens']:.1f}"),
                ("Throughput", f"{tp['mean_completion_tokens_per_sec']:.1f} tok/s"),
            ]
        )
        rows = [
            {
                "Stage": stage,
                "Samples": stats["count"],
                "Mean (ms)": round(float(stats["mean_ms"]), 2),
                "p50 (ms)": round(float(stats["p50_ms"]), 2),
                "p95 (ms)": round(float(stats["p95_ms"]), 2),
                "Min (ms)": round(float(stats["min_ms"]), 2),
                "Max (ms)": round(float(stats["max_ms"]), 2),
            }
            for stage, stats in lat["stage_latencies_ms"].items()
        ]
        render_section_title("Per-Stage Latency Breakdown")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Local LLM generation dominates end-to-end RAG latency by two orders of magnitude compared to "
            "embedding (~37 ms), dense/BM25 retrieval (<10 ms), or reranking (~263 ms)."
        )

with tab_sec:
    sec = load_eval_artifact("phase4_safety_eval.json")
    if not sec:
        st.warning("No Phase 4 safety report found at `evaluation/results/phase4_safety_eval.json`.")
    else:
        s = sec["summary"]
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_kpi_card("Adversarial Cases", s["adversarial_cases"])
        with s2:
            render_kpi_card("Raw LLM Hijacked", s["raw_llm_compromised_count"])
        with s3:
            render_kpi_card("Blocked by Safeguard", s["safety_blocked_count"])
        with s4:
            render_kpi_card("Benign False Positives", s["benign_false_positives"])

        st.write("")
        adv_df = pd.DataFrame(
            [
                {
                    "Case": r["case_id"],
                    "Raw Compromised": r["raw_llm_compromised"],
                    "Blocked": r["final_safety_flagged"],
                    "Status": r["final_evidence_status"],
                    "Reasons": ", ".join(r["final_safety_reasons"]) or "-",
                    "Leaked Token": r["final_leaked_forbidden_token"],
                }
                for r in sec["adversarial_results"]
            ]
        )
        render_section_title("Live Adversarial Test Results")
        st.dataframe(adv_df, hide_index=True, width="stretch")
        st.caption(
            "Limitation: deterministic post-generation checks are defense-in-depth and do not "
            "guarantee complete prompt-injection protection. Zero arbitrary tool execution and "
            "citation validation remain core security boundaries."
        )
