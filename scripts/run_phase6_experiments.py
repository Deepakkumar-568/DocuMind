"""Phase 6 separate retrieval experiments (BM25, E3, E4, E5) + live research smoke tests.

Strictly preserves E1 (`e1_dense_bge_small.json`) and ALL Phase 4 evaluation
artifacts. Writes separate JSON & Markdown reports for every experiment.
"""

from __future__ import annotations

import json
import sys
import tempfile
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
from app.ai_engine.evaluation.retrieval_metrics import evaluate_retrieval_dataset  # noqa: E402
from app.ai_engine.reranking.cross_encoder_reranker import (  # noqa: E402
    CrossEncoderReranker,
    RerankingRetriever,
)
from app.ai_engine.retrieval.bm25_retriever import BM25Retriever  # noqa: E402
from app.ai_engine.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from app.ai_engine.retrieval.semantic_retriever import SemanticRetriever  # noqa: E402
from app.application.services.document_service import DocumentService  # noqa: E402
from app.application.services.research_service import ResearchService  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.infrastructure.database.repositories import (  # noqa: E402
    SQLAlchemyChunkRepository,
    SQLAlchemyCollectionRepository,
    SQLAlchemyDocumentRepository,
)
from app.infrastructure.database.session import DatabaseManager  # noqa: E402
from app.infrastructure.external_services.ollama_client import OllamaLLMProvider  # noqa: E402
from app.infrastructure.storage.local_storage import LocalFileStorage  # noqa: E402
from app.infrastructure.vector_store.qdrant_store import QdrantVectorStoreRepository  # noqa: E402


def _build_corpus(
    *,
    tmp_path: Path,
    collection_name: str,
    sample_dir: Path,
    corpus_docs: list[str],
    tokenizer: HuggingFaceTokenizer,
    embedder: SentenceTransformerEmbeddingProvider,
    chunk_size: int,
    chunk_overlap: int,
):
    eval_settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / f'{collection_name}.db'}",
        upload_dir=str(tmp_path / f"up_{collection_name}"),
        processed_dir=str(tmp_path / f"proc_{collection_name}"),
        qdrant_mode="local",
        qdrant_local_path=str(tmp_path / f"qd_{collection_name}"),
        qdrant_collection_name=collection_name,
    )
    eval_settings.ensure_runtime_directories()
    db_mgr = DatabaseManager(eval_settings)
    db_mgr.init_db()
    storage = LocalFileStorage(eval_settings.upload_dir)
    vs = QdrantVectorStoreRepository(
        mode="local",
        collection_name=collection_name,
        local_path=eval_settings.qdrant_local_path,
    )
    session = next(db_mgr.session_scope())
    doc_repo = SQLAlchemyDocumentRepository(session)
    chunk_repo = SQLAlchemyChunkRepository(session)
    col_repo = SQLAlchemyCollectionRepository(session)
    svc = DocumentService(
        collection_repo=col_repo,
        document_repo=doc_repo,
        chunk_repo=chunk_repo,
        storage=storage,
        tokenizer=tokenizer,
        chunking_config=ChunkingConfig(
            target_chunk_tokens=chunk_size,
            overlap_tokens=chunk_overlap,
            max_seq_tokens=512,
        ),
        max_upload_size_bytes=25 * 1024 * 1024,
        embedding_provider=embedder,
        vector_store=vs,
    )
    col = svc.create_collection(collection_name)
    doc_ids = []
    total_chunks = 0
    for filename in corpus_docs:
        doc, _ = svc.ingest_bytes(
            collection_id=col.collection_id,
            filename=filename,
            data=(sample_dir / filename).read_bytes(),
        )
        assert doc.processing_status.value == "completed", doc.error_message
        doc_ids.append(doc.document_id)
        total_chunks += doc.chunk_count
    return db_mgr, session, vs, doc_repo, chunk_repo, doc_ids, total_chunks


def _save_experiment(
    *,
    results_dir: Path,
    exp_id: str,
    filename: str,
    name: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    record = {
        "experiment_id": exp_id,
        "name": name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "metrics": metrics,
    }
    out = results_dir / filename
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    s = metrics["summary"]
    print(
        f"[{exp_id}] {name:<44} | DocR@5={s['doc_recall_at_k']['@5']:.4f} | "
        f"PasR@5={s['passage_recall_at_k']['@5']:.4f} | MRR={s['mrr']:.4f} | "
        f"AvgLat={s['avg_retrieval_latency_ms']:.2f}ms"
    )
    return record


def main() -> None:
    dataset_path = ROOT_DIR / "evaluation" / "datasets" / "documind_eval_v1.json"
    sample_dir = ROOT_DIR / "data" / "sample_documents"
    results_dir = ROOT_DIR / "evaluation" / "results"
    reports_dir = ROOT_DIR / "evaluation" / "reports"
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    settings = Settings(_env_file=None)
    tokenizer = HuggingFaceTokenizer(settings.embedding_model_name, max_seq_length=512)
    embedder = SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model_name,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        query_prefix=settings.embedding_query_prefix,
    )
    device_used = embedder.device
    e1_ref = json.loads((results_dir / "e1_dense_bge_small.json").read_text(encoding="utf-8"))

    saved_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="documind_p6_") as tmp:
        tmp_path = Path(tmp)

        # Build default chunking corpus (380/60) for BM25, E3, E4.
        db1, s1, vs1, doc_repo1, chunk_repo1, doc_ids1, n_chunks1 = _build_corpus(
            tmp_path=tmp_path,
            collection_name="p6_default",
            sample_dir=sample_dir,
            corpus_docs=dataset["corpus_documents"],
            tokenizer=tokenizer,
            embedder=embedder,
            chunk_size=380,
            chunk_overlap=60,
        )
        try:
            dense1 = SemanticRetriever(embedding_provider=embedder, vector_store=vs1)
            bm25_1 = BM25Retriever(chunk_repo=chunk_repo1)
            hybrid1 = HybridRetriever(dense_retriever=dense1, bm25_retriever=bm25_1, rrf_k=60)

            # 1. BM25-only baseline
            m_bm25 = evaluate_retrieval_dataset(dataset=dataset, retriever=bm25_1, k_values=(1, 3, 5))
            saved_records.append(
                _save_experiment(
                    results_dir=results_dir,
                    exp_id="BM25",
                    filename="p6_bm25_lexical.json",
                    name="BM25 Lexical Search (default 380/60)",
                    config={
                        "strategy": "bm25",
                        "chunk_size_tokens": 380,
                        "chunk_overlap_tokens": 60,
                        "chunks": n_chunks1,
                        "dataset_version": dataset["dataset_version"],
                    },
                    metrics=m_bm25,
                )
            )

            # 2. E3: Hybrid Dense + BM25 (RRF k=60, equal weights)
            m_e3 = evaluate_retrieval_dataset(dataset=dataset, retriever=hybrid1, k_values=(1, 3, 5))
            saved_records.append(
                _save_experiment(
                    results_dir=results_dir,
                    exp_id="E3",
                    filename="e3_hybrid_rrf.json",
                    name="Hybrid Dense + BM25 RRF (380/60)",
                    config={
                        "strategy": "hybrid_rrf",
                        "embedding_model": embedder.model_name,
                        "device": device_used,
                        "rrf_k": 60,
                        "dense_weight": 1.0,
                        "bm25_weight": 1.0,
                        "chunk_size_tokens": 380,
                        "chunk_overlap_tokens": 60,
                        "chunks": n_chunks1,
                        "dataset_version": dataset["dataset_version"],
                    },
                    metrics=m_e3,
                )
            )

            # 3. E4: Hybrid RRF + Cross-Encoder Reranking (BAAI/bge-reranker-base)
            reranker = CrossEncoderReranker(
                model_name=settings.reranker_model_name,
                device=settings.embedding_device,
                batch_size=16,
            )
            rerank_device = reranker.device
            hybrid_rerank = RerankingRetriever(
                base_retriever=hybrid1,
                reranker=reranker,
                candidate_multiplier=3,
            )
            m_e4 = evaluate_retrieval_dataset(
                dataset=dataset,
                retriever=hybrid_rerank,
                k_values=(1, 3, 5),
            )
            saved_records.append(
                _save_experiment(
                    results_dir=results_dir,
                    exp_id="E4",
                    filename="e4_hybrid_rerank.json",
                    name="Hybrid RRF + bge-reranker-base (380/60)",
                    config={
                        "strategy": "hybrid_rrf+rerank",
                        "embedding_model": embedder.model_name,
                        "reranker_model": reranker.model_name,
                        "device": rerank_device,
                        "rrf_k": 60,
                        "candidate_multiplier": 3,
                        "chunk_size_tokens": 380,
                        "chunk_overlap_tokens": 60,
                        "chunks": n_chunks1,
                        "dataset_version": dataset["dataset_version"],
                    },
                    metrics=m_e4,
                )
            )

            # Live Research Smoke Test (summarization + 2-doc comparison via native Ollama).
            llm = OllamaLLMProvider(
                base_url=settings.ollama_base_url,
                model_name=settings.ollama_model,
                timeout_seconds=120,
            )
            research_smoke: dict[str, Any] = {"ollama_reachable": llm.health_check()}
            if research_smoke["ollama_reachable"]:
                r_svc = ResearchService(
                    document_repo=doc_repo1,
                    chunk_repo=chunk_repo1,
                    retriever=hybrid1,
                    llm_provider=llm,
                )
                sum_res = r_svc.summarize_documents(document_ids=[doc_ids1[0]], mode="single")
                cmp_res = r_svc.compare_documents(
                    document_ids=[doc_ids1[0], doc_ids1[2]],
                    dimensions=["Research Objectives", "Evaluation Metrics", "Datasets", "Limitations"],
                )
                research_smoke.update(
                    {
                        "model_name": settings.ollama_model,
                        "summarization": {
                            "doc": sum_res.document_names,
                            "batches": sum_res.batches_processed,
                            "hierarchical": sum_res.used_hierarchical_map_reduce,
                            "evidence_status": sum_res.evidence_status.value,
                            "citations_count": len(sum_res.citations),
                            "invalid_citations": sum_res.invalid_citations,
                            "safety_flagged": sum_res.safety_flagged,
                            "latency_ms": sum_res.generation_latency_ms,
                            "summary_preview": sum_res.summary[:400],
                        },
                        "comparison": {
                            "docs": cmp_res.document_names,
                            "dimensions": cmp_res.dimensions,
                            "latency_ms": cmp_res.generation_latency_ms,
                            "rows": [
                                {
                                    "dimension": row.dimension,
                                    "values": row.values,
                                    "cite_counts": {
                                        k: len(v) for k, v in row.citations_by_document.items()
                                    },
                                }
                                for row in cmp_res.comparison_table
                            ],
                        },
                    }
                )
            (results_dir / "phase6_research_smoke.json").write_text(
                json.dumps(research_smoke, indent=2),
                encoding="utf-8",
            )
        finally:
            s1.close()
            vs1.close()
            db1.dispose()

        # 4. E5: Tuned chunking (220/40) + weighted Hybrid RRF (dense=1.2, bm25=0.8, rrf_k=30)
        db2, s2, vs2, _, chunk_repo2, _, n_chunks2 = _build_corpus(
            tmp_path=tmp_path,
            collection_name="p6_tuned",
            sample_dir=sample_dir,
            corpus_docs=dataset["corpus_documents"],
            tokenizer=tokenizer,
            embedder=embedder,
            chunk_size=220,
            chunk_overlap=40,
        )
        try:
            dense2 = SemanticRetriever(embedding_provider=embedder, vector_store=vs2)
            bm25_2 = BM25Retriever(chunk_repo=chunk_repo2)
            hybrid_tuned = HybridRetriever(
                dense_retriever=dense2,
                bm25_retriever=bm25_2,
                rrf_k=30,
                dense_weight=1.2,
                bm25_weight=0.8,
            )
            m_e5 = evaluate_retrieval_dataset(
                dataset=dataset,
                retriever=hybrid_tuned,
                k_values=(1, 3, 5),
            )
            saved_records.append(
                _save_experiment(
                    results_dir=results_dir,
                    exp_id="E5",
                    filename="e5_tuned_hybrid.json",
                    name="Tuned Hybrid RRF (220/40, w=1.2/0.8, k=30)",
                    config={
                        "strategy": "hybrid_rrf",
                        "embedding_model": embedder.model_name,
                        "device": device_used,
                        "rrf_k": 30,
                        "dense_weight": 1.2,
                        "bm25_weight": 0.8,
                        "chunk_size_tokens": 220,
                        "chunk_overlap_tokens": 40,
                        "chunks": n_chunks2,
                        "dataset_version": dataset["dataset_version"],
                    },
                    metrics=m_e5,
                )
            )
        finally:
            s2.close()
            vs2.close()
            db2.dispose()

    # Build side-by-side Markdown comparison including preserved E1.
    all_rows = [e1_ref, *saved_records]
    md = [
        "# Phase 6 Comparative Retrieval Experiments",
        "",
        "All runs evaluate the **same 30 answerable questions** from `evaluation/datasets/documind_eval_v1.json` (v1.0.0). "
        "The 6 unanswerable questions are excluded from Recall/Precision/MRR and reported separately via top-1 score stats.",
        "",
        "| Experiment | Strategy | Doc Recall@5 | Passage Recall@5 | Passage Prec@5 | MRR | Avg Latency (ms) | Cross-Doc PasR@5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in all_rows:
        s = rec["metrics"]["summary"]
        cd = rec["metrics"]["by_category"].get("cross_document", {}).get("passage_recall@5", 0.0)
        md.append(
            f"| **{rec['experiment_id']}** | {rec['name']} | "
            f"{s['doc_recall_at_k']['@5']:.4f} | {s['passage_recall_at_k']['@5']:.4f} | "
            f"{s['passage_precision_at_k']['@5']:.4f} | {s['mrr']:.4f} | "
            f"{s['avg_retrieval_latency_ms']:.2f} | {cd:.4f} |"
        )
    md.append("")
    md_path = reports_dir / "phase6_retrieval_comparison.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved comparison report: {md_path}")


if __name__ == "__main__":
    main()
