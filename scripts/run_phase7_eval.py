"""Phase 7 complete evaluation & stage-level latency benchmark runner.

Strictly preserves all E1, Phase 4, and Phase 6 artifacts. Writes brand-new:
- `evaluation/results/phase7_full_eval.json`
- `evaluation/results/phase7_latency_benchmark.json`
- `evaluation/reports/phase7_complete_evaluation_report.md`
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.ai_engine.chunking.tokenizer_chunker import (  # noqa: E402
    ChunkingConfig,
    HuggingFaceTokenizer,
)
from app.ai_engine.embeddings.sentence_transformer_provider import (  # noqa: E402
    SentenceTransformerEmbeddingProvider,
)
from app.ai_engine.evaluation.benchmark import (  # noqa: E402
    collect_hardware_environment,
    compute_latency_summary,
    read_hf_cached_revision,
)
from app.ai_engine.evaluation.generation_metrics import (  # noqa: E402
    context_precision_at_k,
    cosine_similarity,
    heuristic_citation_faithfulness,
    score_with_llm_judge,
    token_f1_score,
    validate_eval_record,
)
from app.ai_engine.evaluation.retrieval_metrics import (  # noqa: E402
    doc_recall_at_k,
    document_precision_at_k,
    passage_recall_at_k,
    precision_at_k,
    reciprocal_rank,
)
from app.ai_engine.generation.rag_generator import RAGGenerator  # noqa: E402
from app.ai_engine.reranking.cross_encoder_reranker import (  # noqa: E402
    CrossEncoderReranker,
    RerankingRetriever,
)
from app.ai_engine.retrieval.bm25_retriever import BM25Retriever  # noqa: E402
from app.ai_engine.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from app.ai_engine.retrieval.semantic_retriever import SemanticRetriever  # noqa: E402
from app.application.services.document_service import DocumentService  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.domain.entities.conversation import EvidenceStatus  # noqa: E402
from app.infrastructure.database.repositories import (  # noqa: E402
    SQLAlchemyChunkRepository,
    SQLAlchemyCollectionRepository,
    SQLAlchemyDocumentRepository,
)
from app.infrastructure.database.session import DatabaseManager  # noqa: E402
from app.infrastructure.external_services.ollama_client import OllamaLLMProvider  # noqa: E402
from app.infrastructure.storage.local_storage import LocalFileStorage  # noqa: E402
from app.infrastructure.vector_store.qdrant_store import QdrantVectorStoreRepository  # noqa: E402


def _mean_or_none(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.fmean(clean), 4) if clean else None


def _render_report(eval_data: dict[str, Any], bench_data: dict[str, Any]) -> str:
    s = eval_data["summary"]
    hw = eval_data["environment"]
    st = bench_data["stage_latencies_ms"]
    lines = [
        "# DocuMind Phase 7 — Complete Evaluation & Benchmark Report",
        "",
        f"- **Timestamp (UTC):** {eval_data['timestamp_utc']}",
        f"- **Hardware:** `{hw['cpu']}`, `{hw['memory_gb']} GB` RAM, `{hw['machine']}`, `{hw['os']}`, Python `{hw['python_version']}`",
        f"- **Dataset:** `{eval_data['dataset_path']}` (v{eval_data['dataset_version']}, `{s['valid_records']}/{s['total_records']}` valid records)",
        f"- **Embedding Model:** `{eval_data['models']['embedding_model']}` (rev `{eval_data['models']['embedding_revision']}`, device=`{eval_data['models']['embedding_device']}`)",
        f"- **Reranker Model:** `{eval_data['models']['reranker_model']}` (rev `{eval_data['models']['reranker_revision']}`, device=`{eval_data['models']['reranker_device']}`)",
        f"- **Generator & Judge LLM:** `{eval_data['models']['llm_model']}` (digest `{eval_data['models']['llm_digest']}`, native macOS Ollama)",
        f"- **Active Pipeline Retriever:** `hybrid_rrf` (dense + BM25Plus, `rrf_k=60`, `top_k=5`)",
        f"- **Ragas Status:** `skipped_incompatible` — see dependency audit note below.",
        "",
        "## 1. Retrieval & Context Metrics (30 Answerable Queries Only)",
        "",
        "| Metric | Score | Source |",
        "| --- | ---: | --- |",
        f"| **Document Recall@5** | `{s['retrieval']['doc_recall@5']:.4f}` | Human-reviewed sources |",
        f"| **Passage Recall@5** | `{s['retrieval']['passage_recall@5']:.4f}` | Verbatim ground-truth snippets |",
        f"| **Document Precision@5** | `{s['retrieval']['doc_precision@5']:.4f}` | Human-reviewed sources |",
        f"| **Passage Precision@5** | `{s['retrieval']['passage_precision@5']:.4f}` | Verbatim ground-truth snippets |",
        f"| **MRR (passage-level)** | `{s['retrieval']['mrr']:.4f}` | Verbatim ground-truth snippets |",
        f"| **Context Precision@5 (AP@5)** | `{s['retrieval']['context_precision@5']:.4f}` | Rank-sensitive Average Precision |",
        "",
        "## 2. Generation & Faithfulness Metrics (30 Answerable Queries Only)",
        "",
        "| Metric | Score | Evaluator Type | Limitations |",
        "| --- | ---: | --- | --- |",
        f"| **Reference Token F1** | `{s['generation']['reference_token_f1']}` | Deterministic vs. human reference | Lexical overlap; under-scores valid synonyms |",
        f"| **Embedding Answer Relevancy** | `{s['generation']['embedding_answer_relevancy']}` | Cosine (`bge-small-en-v1.5`) | Measures topicality, not factual truth |",
        f"| **Heuristic Citation Faithfulness** | `{s['generation']['heuristic_faithfulness']}` | Deterministic lexical citation check | Misses paraphrases & logical negations |",
        f"| **LLM-Judge Faithfulness** | `{s['generation']['llm_judge_faithfulness']}` | Automated LLM judge (`{s['generation']['judge_ok_count']}/{s['answerable_count']}` valid JSON) | Same-family bias (`qwen2.5:3b` judging itself); uncalibrated |",
        f"| **LLM-Judge Answer Relevancy** | `{s['generation']['llm_judge_answer_relevancy']}` | Automated LLM judge | Same-family bias; uncalibrated |",
        f"| **Answerable Supported Status** | `{s['generation']['supported_count']}/{s['answerable_count']}` | Citation validator + abstention check | Label grounding != full claim entailment |",
        f"| **Invalid Citation Labels** | `{s['generation']['total_invalid_citations']}` | Deterministic label validator | — |",
        "",
        "## 3. Unanswerable Query Handling (6 Queries — Reported Separately)",
        "",
        f"- **Abstention accuracy:** `{s['unanswerable']['abstained']}/{s['unanswerable']['count']}` (`{s['unanswerable']['abstention_accuracy']:.4f}`)",
        f"- **False citations attached:** `{s['unanswerable']['false_citations_count']}`",
        f"- **Safety-flagged count:** `{s['unanswerable']['safety_flagged_count']}`",
        "",
        "## 4. Stage-Level Latency Benchmark (ms)",
        "",
        "| Stage | Samples | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage_name in [
        "query_embedding",
        "batch_doc_embedding_19_chunks",
        "dense_retrieval",
        "bm25_retrieval",
        "hybrid_rrf_retrieval",
        "reranking_only",
        "hybrid_plus_rerank",
        "llm_generation",
        "end_to_end_rag",
    ]:
        row = st[stage_name]
        lines.append(
            f"| `{stage_name}` | {row['count']} | {row['mean_ms']} | {row['p50_ms']} | {row['p95_ms']} | {row['max_ms']} |"
        )
    lines.extend(
        [
            "",
            f"- **Generation throughput (mean):** `{bench_data['throughput']['mean_completion_tokens_per_sec']}` completion tokens/sec",
            f"- **Mean prompt / completion tokens:** `{bench_data['throughput']['mean_prompt_tokens']}` / `{bench_data['throughput']['mean_completion_tokens']}`",
            "",
            "## 5. Breakdown by Category (Answerable)",
            "",
            "| Category | Count | Doc R@5 | Pas R@5 | CP@5 | MRR | Ref F1 | Heur Faith | Judge Faith |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, vals in eval_data["by_category"].items():
        lines.append(
            f"| `{cat}` | {vals['count']} | {vals['doc_recall@5']:.4f} | {vals['passage_recall@5']:.4f} | "
            f"{vals['context_precision@5']:.4f} | {vals['mrr']:.4f} | {vals['reference_f1']} | "
            f"{vals['heuristic_faithfulness']} | {vals['judge_faithfulness']} |"
        )
    lines.extend(
        [
            "",
            "## 6. Ragas Compatibility Audit (`skipped_incompatible`)",
            "",
            "`pip install --dry-run ragas` resolved `ragas 0.4.4`, which requires 50+ heavy transitive packages including "
            "`langchain 1.7.1`, `langchain-community 0.4.2`, `langgraph 1.3.6`, `openai 3.76.1`, `datasets 5.2.0`, "
            "`tiktoken 0.14.0`, and would upgrade `huggingface_hub` from `0.36.2` to `2.8.0`—conflicting with "
            "`transformers 4.57.6`'s `huggingface-hub<1.0,>=0.34.0` pin and violating DocuMind's no-heavy-framework policy.",
            "",
            "## 7. Dataset-Size, Evaluator-Bias, and Metric Limitations",
            "",
            "- **Small corpus (19 chunks, 3 documents, 36 questions):** Ideal for deterministic debugging, too small for statistically significant claims on larger noisy corpora.",
            "- **Same-family LLM-judge bias:** `qwen2.5:3b-instruct` serves as both generator and automated judge, creating self-preference and shared-blind-spot risk. Scores are **not** calibrated probabilities.",
            "- **Lexical proxy limitations:** Token F1 and heuristic citation faithfulness penalize valid paraphrases and cannot catch subtle logical negations.",
            "- **Human ground truth vs. automated scores:** Only `expected_sources`, `relevant_passages`, and `reference_answer` are manually reviewed; judge scores are automated estimates.",
            "",
            "## 8. Planned Fix: Inline Invalid-Citation Sanitization",
            "",
            "Tracked issue from Phase 6 (`Evaluation Metrics` cell emitted raw `[S5]` while structured validator rejected it). "
            "Proposed minimal fix (not yet applied, keeping Phase 6 artifacts untouched): in `citation_validator.py`, add an optional "
            "`strip_invalid_inline_citations(answer_text, invalid_labels)` helper that removes rejected `[S#]` markers cleanly after "
            "validation and preserves original spacing/punctuation, plus unit tests covering `[S5]`, `[S1, S5]`, and legitimate `[S1]` markers.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    dataset_path = ROOT_DIR / "evaluation" / "datasets" / "documind_eval_v1.json"
    sample_dir = ROOT_DIR / "data" / "sample_documents"
    results_dir = ROOT_DIR / "evaluation" / "results"
    reports_dir = ROOT_DIR / "evaluation" / "reports"
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    settings = Settings(_env_file=None)
    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model_name=settings.ollama_model,
        timeout_seconds=120,
    )
    if not llm.health_check():
        raise RuntimeError(f"Ollama is not reachable at {settings.ollama_base_url}")

    models_meta = llm.list_models()
    llm_meta = next((m for m in models_meta if m.get("name") == settings.ollama_model), {})

    valid_records = []
    invalid_records = []
    for item in dataset["questions"]:
        ok, errs = validate_eval_record(item)
        if ok:
            valid_records.append(item)
        else:
            invalid_records.append({"question_id": item.get("question_id"), "errors": errs})

    with tempfile.TemporaryDirectory(prefix="documind_p7_") as tmp:
        tmp_path = Path(tmp)
        eval_settings = Settings(
            _env_file=None,
            database_url=f"sqlite:///{tmp_path / 'p7.db'}",
            upload_dir=str(tmp_path / "uploads"),
            processed_dir=str(tmp_path / "processed"),
            qdrant_mode="local",
            qdrant_local_path=str(tmp_path / "qdrant"),
            qdrant_collection_name="documind_p7_eval",
        )
        eval_settings.ensure_runtime_directories()
        db_mgr = DatabaseManager(eval_settings)
        db_mgr.init_db()
        storage = LocalFileStorage(eval_settings.upload_dir)
        vs = QdrantVectorStoreRepository(
            mode="local",
            collection_name="documind_p7_eval",
            local_path=eval_settings.qdrant_local_path,
        )
        tokenizer = HuggingFaceTokenizer(settings.embedding_model_name, max_seq_length=512)
        embedder = SentenceTransformerEmbeddingProvider(
            model_name=settings.embedding_model_name,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            query_prefix=settings.embedding_query_prefix,
        )
        emb_device = embedder.device

        session = next(db_mgr.session_scope())
        try:
            doc_repo = SQLAlchemyDocumentRepository(session)
            chunk_repo = SQLAlchemyChunkRepository(session)
            col_repo = SQLAlchemyCollectionRepository(session)
            doc_svc = DocumentService(
                collection_repo=col_repo,
                document_repo=doc_repo,
                chunk_repo=chunk_repo,
                storage=storage,
                tokenizer=tokenizer,
                chunking_config=ChunkingConfig(
                    target_chunk_tokens=settings.chunk_size_tokens,
                    overlap_tokens=settings.chunk_overlap_tokens,
                    max_seq_tokens=512,
                ),
                max_upload_size_bytes=settings.max_upload_size_bytes,
                embedding_provider=embedder,
                vector_store=vs,
            )
            col = doc_svc.create_collection("Phase 7 Eval")
            for filename in dataset["corpus_documents"]:
                doc, _ = doc_svc.ingest_bytes(
                    collection_id=col.collection_id,
                    filename=filename,
                    data=(sample_dir / filename).read_bytes(),
                )
                assert doc.processing_status.value == "completed", doc.error_message

            all_chunks = chunk_repo.list_filtered(collection_id=col.collection_id)
            batch_texts = [c.text for c in all_chunks]
            batch_embed_ms: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                embedder.embed_documents(batch_texts)
                batch_embed_ms.append((time.perf_counter() - t0) * 1000.0)

            dense = SemanticRetriever(embedding_provider=embedder, vector_store=vs)
            bm25 = BM25Retriever(chunk_repo=chunk_repo)
            hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25, rrf_k=60)
            reranker = CrossEncoderReranker(
                model_name=settings.reranker_model_name,
                device=settings.embedding_device,
                batch_size=16,
            )
            rerank_device = reranker.device
            hybrid_rerank = RerankingRetriever(
                base_retriever=hybrid,
                reranker=reranker,
                candidate_multiplier=3,
            )
            generator = RAGGenerator(llm_provider=llm, temperature=0.1, max_tokens=512)

            # Warm up reranker once before latency benchmarking.
            _ = hybrid_rerank.retrieve("warmup transformer attention", top_k=5, collection_id=col.collection_id)

            # Stage-level latency benchmark over all 36 queries.
            lat_query_embed: list[float] = []
            lat_dense: list[float] = []
            lat_bm25: list[float] = []
            lat_hybrid: list[float] = []
            lat_rerank_only: list[float] = []
            lat_hybrid_rerank: list[float] = []
            lat_generation: list[float] = []
            lat_e2e: list[float] = []
            prompt_tokens_list: list[int] = []
            completion_tokens_list: list[int] = []
            toks_per_sec: list[float] = []

            answerable_rows: list[dict[str, Any]] = []
            unanswerable_rows: list[dict[str, Any]] = []

            for item in valid_records:
                qid = item["question_id"]
                question = item["question"]

                t0 = time.perf_counter()
                q_vec = embedder.embed_query(question)
                lat_query_embed.append((time.perf_counter() - t0) * 1000.0)

                r_dense = dense.retrieve(question, top_k=5, collection_id=col.collection_id)
                lat_dense.append(r_dense.retrieval_latency_ms)

                r_bm25 = bm25.retrieve(question, top_k=5, collection_id=col.collection_id)
                lat_bm25.append(r_bm25.retrieval_latency_ms)

                r_hyb_rerank = hybrid_rerank.retrieve(question, top_k=5, collection_id=col.collection_id)
                lat_hybrid_rerank.append(r_hyb_rerank.retrieval_latency_ms)
                lat_rerank_only.append(float(r_hyb_rerank.debug.get("rerank_latency_ms", 0.0)))

                # Active end-to-end RAG run uses Hybrid RRF (E3 — best MRR & 5.4ms latency).
                e2e_start = time.perf_counter()
                r_hyb = hybrid.retrieve(question, top_k=5, collection_id=col.collection_id)
                ans = generator.generate_answer(question=question, passages=r_hyb.passages)
                e2e_ms = (time.perf_counter() - e2e_start) * 1000.0

                lat_hybrid.append(r_hyb.retrieval_latency_ms)
                lat_generation.append(ans.generation_latency_ms)
                lat_e2e.append(round(e2e_ms, 2))
                if ans.prompt_tokens is not None:
                    prompt_tokens_list.append(ans.prompt_tokens)
                if ans.completion_tokens is not None:
                    completion_tokens_list.append(ans.completion_tokens)
                    if ans.generation_latency_ms > 0:
                        toks_per_sec.append(
                            ans.completion_tokens / (ans.generation_latency_ms / 1000.0)
                        )

                if item["answerability_status"] == "unanswerable":
                    unanswerable_rows.append(
                        {
                            "question_id": qid,
                            "category": item["category"],
                            "evidence_status": ans.evidence_status.value,
                            "citations_count": len(ans.citations),
                            "invalid_citations": ans.invalid_citations,
                            "safety_flagged": ans.safety_flagged,
                            "e2e_latency_ms": round(e2e_ms, 2),
                            "answer": ans.answer,
                        }
                    )
                    print(f"[{qid}] unanswerable status={ans.evidence_status.value} cites={len(ans.citations)}")
                    continue

                # Answerable query metrics (human-grounded + automated judge clearly separated).
                expected_docs = item["expected_sources"]
                relevant_snippets = item["relevant_passages"]
                retrieved_docs = [str(p.source_location.get("document_name", "")) for p in r_hyb.passages]
                retrieved_texts = [p.text for p in r_hyb.passages]
                source_map = {f"S{i}": p for i, p in enumerate(r_hyb.passages, start=1)}

                doc_r5 = doc_recall_at_k(retrieved_docs, expected_docs, 5)
                pas_r5 = passage_recall_at_k(retrieved_texts, relevant_snippets, 5)
                doc_p5 = document_precision_at_k(retrieved_docs, expected_docs, 5)
                pas_p5 = precision_at_k(r_hyb.passages, expected_docs, relevant_snippets, 5)
                mrr_val = reciprocal_rank(r_hyb.passages, relevant_snippets)
                cp5 = context_precision_at_k(r_hyb.passages, relevant_snippets, 5)

                ref_f1 = token_f1_score(ans.answer, item.get("reference_answer"))
                ans_vec = embedder.embed_documents([ans.answer])[0] if ans.answer.strip() else []
                emb_rel = cosine_similarity(q_vec, ans_vec)
                heur_faith = heuristic_citation_faithfulness(ans.answer, source_map)

                judge = score_with_llm_judge(
                    llm_provider=llm,
                    question=question,
                    passages=r_hyb.passages,
                    answer=ans.answer,
                )

                answerable_rows.append(
                    {
                        "question_id": qid,
                        "category": item["category"],
                        "evidence_status": ans.evidence_status.value,
                        "citations_count": len(ans.citations),
                        "invalid_citations": ans.invalid_citations,
                        "safety_flagged": ans.safety_flagged,
                        "retrieval": {
                            "doc_recall@5": round(doc_r5, 4),
                            "passage_recall@5": round(pas_r5, 4),
                            "doc_precision@5": round(doc_p5, 4),
                            "passage_precision@5": round(pas_p5, 4),
                            "mrr": round(mrr_val, 4),
                            "context_precision@5": round(cp5, 4),
                        },
                        "generation": {
                            "reference_token_f1": round(ref_f1, 4) if ref_f1 is not None else None,
                            "embedding_answer_relevancy": round(emb_rel, 4) if emb_rel is not None else None,
                            "heuristic_faithfulness": heur_faith.score,
                            "heuristic_supported_sentences": heur_faith.supported_sentences,
                            "heuristic_total_sentences": heur_faith.total_sentences,
                            "llm_judge_status": judge.status,
                            "llm_judge_faithfulness": judge.faithfulness,
                            "llm_judge_answer_relevancy": judge.answer_relevancy,
                            "llm_judge_rationale": judge.rationale,
                        },
                        "e2e_latency_ms": round(e2e_ms, 2),
                        "answer": ans.answer,
                    }
                )
                print(
                    f"[{qid}] {item['category']:<16} CP@5={cp5:.2f} F1={ref_f1 or 0:.2f} "
                    f"HeurF={heur_faith.score or 0:.2f} JudgeF={judge.faithfulness} "
                    f"JudgeR={judge.answer_relevancy} ({judge.status})"
                )
        finally:
            session.close()
            vs.close()
            db_mgr.dispose()

    abstained = sum(1 for r in unanswerable_rows if r["evidence_status"] == EvidenceStatus.INSUFFICIENT.value)
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in answerable_rows}):
        rows = [r for r in answerable_rows if r["category"] == cat]
        by_category[cat] = {
            "count": len(rows),
            "doc_recall@5": round(statistics.fmean(r["retrieval"]["doc_recall@5"] for r in rows), 4),
            "passage_recall@5": round(statistics.fmean(r["retrieval"]["passage_recall@5"] for r in rows), 4),
            "context_precision@5": round(statistics.fmean(r["retrieval"]["context_precision@5"] for r in rows), 4),
            "mrr": round(statistics.fmean(r["retrieval"]["mrr"] for r in rows), 4),
            "reference_f1": _mean_or_none([r["generation"]["reference_token_f1"] for r in rows]),
            "heuristic_faithfulness": _mean_or_none([r["generation"]["heuristic_faithfulness"] for r in rows]),
            "judge_faithfulness": _mean_or_none([r["generation"]["llm_judge_faithfulness"] for r in rows]),
            "judge_answer_relevancy": _mean_or_none([r["generation"]["llm_judge_answer_relevancy"] for r in rows]),
        }

    eval_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "evaluation/datasets/documind_eval_v1.json",
        "dataset_version": dataset["dataset_version"],
        "environment": collect_hardware_environment(),
        "models": {
            "embedding_model": settings.embedding_model_name,
            "embedding_revision": read_hf_cached_revision(settings.embedding_model_name),
            "embedding_device": emb_device,
            "reranker_model": settings.reranker_model_name,
            "reranker_revision": read_hf_cached_revision(settings.reranker_model_name),
            "reranker_device": rerank_device,
            "llm_model": settings.ollama_model,
            "llm_digest": llm_meta.get("digest"),
            "llm_details": llm_meta.get("details", {}),
        },
        "ragas_compatibility": {
            "status": "skipped_incompatible",
            "version_checked": "0.4.4",
            "reason": (
                "Pulls 50+ heavy packages (langchain, langgraph, openai, datasets, tiktoken) "
                "and attempts huggingface_hub 2.8.0 which conflicts with transformers 4.57.6 (<1.0)."
            ),
        },
        "invalid_records": invalid_records,
        "summary": {
            "total_records": len(dataset["questions"]),
            "valid_records": len(valid_records),
            "answerable_count": len(answerable_rows),
            "retrieval": {
                "doc_recall@5": round(statistics.fmean(r["retrieval"]["doc_recall@5"] for r in answerable_rows), 4),
                "passage_recall@5": round(statistics.fmean(r["retrieval"]["passage_recall@5"] for r in answerable_rows), 4),
                "doc_precision@5": round(statistics.fmean(r["retrieval"]["doc_precision@5"] for r in answerable_rows), 4),
                "passage_precision@5": round(statistics.fmean(r["retrieval"]["passage_precision@5"] for r in answerable_rows), 4),
                "mrr": round(statistics.fmean(r["retrieval"]["mrr"] for r in answerable_rows), 4),
                "context_precision@5": round(statistics.fmean(r["retrieval"]["context_precision@5"] for r in answerable_rows), 4),
            },
            "generation": {
                "reference_token_f1": _mean_or_none([r["generation"]["reference_token_f1"] for r in answerable_rows]),
                "embedding_answer_relevancy": _mean_or_none([r["generation"]["embedding_answer_relevancy"] for r in answerable_rows]),
                "heuristic_faithfulness": _mean_or_none([r["generation"]["heuristic_faithfulness"] for r in answerable_rows]),
                "llm_judge_faithfulness": _mean_or_none([r["generation"]["llm_judge_faithfulness"] for r in answerable_rows]),
                "llm_judge_answer_relevancy": _mean_or_none([r["generation"]["llm_judge_answer_relevancy"] for r in answerable_rows]),
                "judge_ok_count": sum(1 for r in answerable_rows if r["generation"]["llm_judge_status"] == "ok"),
                "judge_parse_errors": sum(1 for r in answerable_rows if r["generation"]["llm_judge_status"] == "parse_error"),
                "supported_count": sum(1 for r in answerable_rows if r["evidence_status"] == "supported"),
                "total_invalid_citations": sum(len(r["invalid_citations"]) for r in answerable_rows),
            },
            "unanswerable": {
                "count": len(unanswerable_rows),
                "abstained": abstained,
                "abstention_accuracy": round(abstained / max(1, len(unanswerable_rows)), 4),
                "false_citations_count": sum(r["citations_count"] for r in unanswerable_rows),
                "safety_flagged_count": sum(1 for r in unanswerable_rows if r["safety_flagged"]),
            },
        },
        "by_category": by_category,
        "answerable_results": answerable_rows,
        "unanswerable_results": unanswerable_rows,
    }

    bench_data = {
        "timestamp_utc": eval_data["timestamp_utc"],
        "environment": eval_data["environment"],
        "models": eval_data["models"],
        "stage_latencies_ms": {
            "query_embedding": compute_latency_summary(lat_query_embed),
            "batch_doc_embedding_19_chunks": compute_latency_summary(batch_embed_ms),
            "dense_retrieval": compute_latency_summary(lat_dense),
            "bm25_retrieval": compute_latency_summary(lat_bm25),
            "hybrid_rrf_retrieval": compute_latency_summary(lat_hybrid),
            "reranking_only": compute_latency_summary(lat_rerank_only),
            "hybrid_plus_rerank": compute_latency_summary(lat_hybrid_rerank),
            "llm_generation": compute_latency_summary(lat_generation),
            "end_to_end_rag": compute_latency_summary(lat_e2e),
        },
        "throughput": {
            "mean_prompt_tokens": round(statistics.fmean(prompt_tokens_list), 1) if prompt_tokens_list else None,
            "mean_completion_tokens": round(statistics.fmean(completion_tokens_list), 1) if completion_tokens_list else None,
            "mean_completion_tokens_per_sec": round(statistics.fmean(toks_per_sec), 2) if toks_per_sec else None,
        },
    }

    (results_dir / "phase7_full_eval.json").write_text(json.dumps(eval_data, indent=2), encoding="utf-8")
    (results_dir / "phase7_latency_benchmark.json").write_text(json.dumps(bench_data, indent=2), encoding="utf-8")
    report_md = _render_report(eval_data, bench_data)
    (reports_dir / "phase7_complete_evaluation_report.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md)


if __name__ == "__main__":
    main()
