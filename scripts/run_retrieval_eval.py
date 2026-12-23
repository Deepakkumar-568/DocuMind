"""Run DocuMind Experiment E1: Dense vector baseline retrieval evaluation.

Ingests the three real sample documents into an isolated persistent local Qdrant
directory using the real `BAAI/bge-small-en-v1.5` tokenizer and embedding model,
evaluates all 36 questions in `evaluation/datasets/documind_eval_v1.json`, and
writes reproducible JSON + Markdown reports under `evaluation/`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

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
from app.ai_engine.retrieval.semantic_retriever import SemanticRetriever  # noqa: E402
from app.application.services.document_service import DocumentService  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.infrastructure.database.repositories import (  # noqa: E402
    SQLAlchemyChunkRepository,
    SQLAlchemyCollectionRepository,
    SQLAlchemyDocumentRepository,
)
from app.infrastructure.database.session import DatabaseManager  # noqa: E402
from app.infrastructure.storage.local_storage import LocalFileStorage  # noqa: E402
from app.infrastructure.vector_store.qdrant_store import QdrantVectorStoreRepository  # noqa: E402


def render_markdown_report(record: dict) -> str:
    cfg = record["config"]
    s = record["metrics"]["summary"]
    sd = s["score_distribution"]
    lines = [
        f"# Experiment {record['experiment_id']}: Dense Vector Baseline",
        "",
        f"- **Timestamp (UTC):** {record['timestamp_utc']}",
        f"- **Dataset:** `{cfg['dataset_path']}` (v{cfg['dataset_version']})",
        f"- **Embedding Model:** `{cfg['embedding_model']}` (dim={cfg['embedding_dim']}, device=`{cfg['device']}`)",
        f"- **Query Prefix:** `{cfg['query_prefix']}`",
        f"- **Vector Store:** Qdrant (`mode={cfg['vector_store_mode']}`, metric=`COSINE`)",
        f"- **Chunking:** target={cfg['chunk_size_tokens']} tokens, overlap={cfg['chunk_overlap_tokens']} tokens, max={cfg['max_seq_tokens']} tokens",
        f"- **Corpus Chunks Indexed:** {record['corpus_stats']['total_chunks']} across {record['corpus_stats']['documents']} documents",
        f"- **Total Runtime:** {record['execution_time_seconds']:.2f}s (ingestion={record['corpus_stats']['ingestion_time_seconds']:.2f}s)",
        "",
        "## Summary Metrics (Answerable Questions Only)",
        "",
        "| Metric | @1 | @3 | @5 |",
        "| --- | ---: | ---: | ---: |",
        f"| **Document Recall@K** | {s['doc_recall_at_k']['@1']:.4f} | {s['doc_recall_at_k']['@3']:.4f} | {s['doc_recall_at_k']['@5']:.4f} |",
        f"| **Passage Recall@K** | {s['passage_recall_at_k']['@1']:.4f} | {s['passage_recall_at_k']['@3']:.4f} | {s['passage_recall_at_k']['@5']:.4f} |",
        f"| **Document Precision@K** | {s['doc_precision_at_k']['@1']:.4f} | {s['doc_precision_at_k']['@3']:.4f} | {s['doc_precision_at_k']['@5']:.4f} |",
        f"| **Passage Precision@K** | {s['passage_precision_at_k']['@1']:.4f} | {s['passage_precision_at_k']['@3']:.4f} | {s['passage_precision_at_k']['@5']:.4f} |",
        "",
        f"- **MRR (passage-level):** `{s['mrr']:.4f}`",
        f"- **Avg / Max Retrieval Latency:** `{s['avg_retrieval_latency_ms']:.2f} ms` / `{s['max_retrieval_latency_ms']:.2f} ms`",
        f"- **Answerable Top-1 Score (mean / min):** `{sd['answerable_top1_mean']}` / `{sd['answerable_top1_min']}`",
        f"- **Unanswerable Top-1 Score (mean / max):** `{sd['unanswerable_top1_mean']}` / `{sd['unanswerable_top1_max']}`",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Count | Doc Recall@5 | Passage Recall@5 | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat, vals in record["metrics"]["by_category"].items():
        lines.append(
            f"| `{cat}` | {vals['count']} | {vals['doc_recall@5']:.4f} | {vals['passage_recall@5']:.4f} | {vals['mrr']:.4f} |"
        )
    lines.append("")
    lines.append("## Per-Query Misses (Passage Recall@5 < 1.0)")
    lines.append("")
    misses = [
        q
        for q in record["metrics"]["per_query"]
        if q["answerability_status"] == "answerable" and q["passage_recall_at_k"]["@5"] < 1.0
    ]
    if not misses:
        lines.append("None — every answerable query retrieved all expected passage snippets in top 5.")
    else:
        for q in misses:
            lines.append(
                f"- `{q['question_id']}` (`{q['category']}`): "
                f"passage_recall@5={q['passage_recall_at_k']['@5']}, "
                f"doc_recall@5={q['doc_recall_at_k']['@5']}, "
                f"mrr={q['mrr']}, top1_score={q['top1_score']}, "
                f"sources={q['retrieved_sources']}"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    overall_start = time.perf_counter()
    dataset_path = ROOT_DIR / "evaluation" / "datasets" / "documind_eval_v1.json"
    sample_dir = ROOT_DIR / "data" / "sample_documents"
    results_dir = ROOT_DIR / "evaluation" / "results"
    reports_dir = ROOT_DIR / "evaluation" / "reports"
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    settings = Settings(_env_file=None)

    with tempfile.TemporaryDirectory(prefix="documind_e1_") as tmp:
        tmp_path = Path(tmp)
        eval_settings = Settings(
            _env_file=None,
            database_url=f"sqlite:///{tmp_path / 'eval.db'}",
            upload_dir=str(tmp_path / "uploads"),
            processed_dir=str(tmp_path / "processed"),
            qdrant_mode="local",
            qdrant_local_path=str(tmp_path / "qdrant"),
            qdrant_collection_name="documind_eval_e1",
        )
        eval_settings.ensure_runtime_directories()

        db_manager = DatabaseManager(eval_settings)
        db_manager.init_db()
        storage = LocalFileStorage(eval_settings.upload_dir)
        vector_store = QdrantVectorStoreRepository(
            mode="local",
            collection_name=eval_settings.qdrant_collection_name,
            local_path=eval_settings.qdrant_local_path,
        )
        tokenizer = HuggingFaceTokenizer(
            model_name=settings.embedding_model_name,
            max_seq_length=512,
        )
        embedder = SentenceTransformerEmbeddingProvider(
            model_name=settings.embedding_model_name,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            query_prefix=settings.embedding_query_prefix,
        )
        # Warm up model once so per-query latency measures search + embed only.
        _ = embedder.dimension

        session = next(db_manager.session_scope())
        try:
            service = DocumentService(
                collection_repo=SQLAlchemyCollectionRepository(session),
                document_repo=SQLAlchemyDocumentRepository(session),
                chunk_repo=SQLAlchemyChunkRepository(session),
                storage=storage,
                tokenizer=tokenizer,
                chunking_config=ChunkingConfig(
                    target_chunk_tokens=settings.chunk_size_tokens,
                    overlap_tokens=settings.chunk_overlap_tokens,
                    max_seq_tokens=512,
                ),
                max_upload_size_bytes=settings.max_upload_size_bytes,
                embedding_provider=embedder,
                vector_store=vector_store,
            )

            ingest_start = time.perf_counter()
            collection = service.create_collection("E1 Eval Corpus")
            total_chunks = 0
            for filename in dataset["corpus_documents"]:
                file_path = sample_dir / filename
                doc, _ = service.ingest_bytes(
                    collection_id=collection.collection_id,
                    filename=filename,
                    data=file_path.read_bytes(),
                )
                if doc.processing_status.value != "completed":
                    raise RuntimeError(f"Failed to ingest {filename}: {doc.error_message}")
                total_chunks += doc.chunk_count
            ingest_seconds = time.perf_counter() - ingest_start

            retriever = SemanticRetriever(
                embedding_provider=embedder,
                vector_store=vector_store,
            )
            metrics = evaluate_retrieval_dataset(
                dataset=dataset,
                retriever=retriever,
                k_values=(1, 3, 5),
            )
        finally:
            session.close()
            vector_store.close()
            db_manager.dispose()

    total_seconds = time.perf_counter() - overall_start
    record = {
        "experiment_id": "E1",
        "name": "Dense Vector Search Baseline (bge-small-en-v1.5)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_time_seconds": round(total_seconds, 2),
        "config": {
            "dataset_path": "evaluation/datasets/documind_eval_v1.json",
            "dataset_version": dataset["dataset_version"],
            "embedding_model": embedder.model_name,
            "embedding_dim": embedder.dimension,
            "device": embedder.device,
            "query_prefix": embedder.query_prefix,
            "vector_store_mode": "local",
            "distance_metric": "COSINE",
            "chunk_size_tokens": settings.chunk_size_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "max_seq_tokens": 512,
            "k_values": [1, 3, 5],
        },
        "corpus_stats": {
            "documents": len(dataset["corpus_documents"]),
            "total_chunks": total_chunks,
            "ingestion_time_seconds": round(ingest_seconds, 2),
        },
        "metrics": metrics,
    }

    json_out = results_dir / "e1_dense_bge_small.json"
    md_out = reports_dir / "e1_dense_bge_small.md"
    json_out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    md_out.write_text(render_markdown_report(record), encoding="utf-8")

    print(render_markdown_report(record))
    print(f"Saved JSON: {json_out}")
    print(f"Saved report: {md_out}")


if __name__ == "__main__":
    main()
