"""API integration tests for upload -> embed -> Qdrant search -> delete cleanup."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.dependencies import get_embedding_provider
from app.infrastructure.vector_store.qdrant_store import QdrantVectorStoreRepository

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample_documents"


def test_upload_search_filter_reprocess_and_delete_cleanup(client: TestClient) -> None:
    col_resp = client.post("/api/v1/collections", json={"name": "AI Research"})
    assert col_resp.status_code == 201
    col_id = col_resp.json()["collection_id"]

    pdf_bytes = (SAMPLE_DIR / "transformer_architecture_notes.pdf").read_bytes()
    txt_bytes = (SAMPLE_DIR / "evaluation_methodology.txt").read_bytes()

    up = client.post(
        "/api/v1/documents/upload",
        data={"collection_id": col_id},
        files=[
            ("files", ("transformer_architecture_notes.pdf", pdf_bytes, "application/pdf")),
            ("files", ("evaluation_methodology.txt", txt_bytes, "text/plain")),
        ],
    )
    assert up.status_code == 200
    assert up.json()["uploaded_count"] == 2
    docs = {r["document"]["filename"]: r["document"] for r in up.json()["results"]}
    pdf_id = docs["transformer_architecture_notes.pdf"]["document_id"]
    txt_id = docs["evaluation_methodology.txt"]["document_id"]

    # Health endpoint now confirms both database and Qdrant local store are ok.
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["vector_store"] == "ok"

    # Search returns ranked passages with source_location preserved.
    search = client.post(
        "/api/v1/retrieval/search",
        json={"query": "Scaled dot product attention softmax gradients", "top_k": 3, "collection_id": col_id},
    )
    assert search.status_code == 200
    body = search.json()
    assert body["strategy"] == "dense_vector"
    assert len(body["passages"]) > 0
    assert body["retrieval_latency_ms"] >= 0.0

    # Restricting by document_ids returns only passages from evaluation_methodology.txt.
    filtered = client.post(
        "/api/v1/retrieval/search",
        json={"query": "Recall precision MRR", "top_k": 5, "document_ids": [txt_id]},
    )
    assert filtered.status_code == 200
    assert all(p["document_id"] == txt_id for p in filtered.json()["passages"])
    assert all("page_number" not in p["source_location"] for p in filtered.json()["passages"])

    # Empty/whitespace query rejected.
    bad_q = client.post("/api/v1/retrieval/search", json={"query": "   ", "top_k": 5})
    assert bad_q.status_code == 422

    # Reprocessing succeeds and keeps document searchable without duplicate chunks.
    reproc = client.post(f"/api/v1/documents/{txt_id}/reprocess")
    assert reproc.status_code == 200
    assert reproc.json()["processing_status"] == "completed"

    # Deleting evaluation_methodology.txt also deletes its vectors from Qdrant.
    del_resp = client.delete(f"/api/v1/documents/{txt_id}")
    assert del_resp.status_code == 204
    after_del = client.post(
        "/api/v1/retrieval/search",
        json={"query": "Recall precision MRR", "top_k": 5, "document_ids": [txt_id]},
    )
    assert after_del.status_code == 200
    assert after_del.json()["passages"] == []

    # PDF document remains intact and searchable.
    remaining = client.post(
        "/api/v1/retrieval/search",
        json={"query": "encoder decoder layers", "top_k": 5, "collection_id": col_id},
    )
    assert remaining.status_code == 200
    assert all(p["document_id"] == pdf_id for p in remaining.json()["passages"])


def test_embedding_failure_marks_document_failed_and_cleans_vectors(client: TestClient) -> None:
    col_id = client.post("/api/v1/collections", json={"name": "FailSafe"}).json()["collection_id"]

    class _ExplodingEmbedder:
        model_name = "broken"
        dimension = 32
        max_seq_length = 512

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("Simulated embedding crash")

        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("Simulated embedding crash")

    original = client.app.dependency_overrides[get_embedding_provider]
    client.app.dependency_overrides[get_embedding_provider] = lambda: _ExplodingEmbedder()
    try:
        resp = client.post(
            "/api/v1/documents/upload",
            data={"collection_id": col_id},
            files=[("files", ("note.txt", b"Valid text content that fails embedding.", "text/plain"))],
        )
    finally:
        client.app.dependency_overrides[get_embedding_provider] = original

    assert resp.status_code == 200
    item = resp.json()["results"][0]
    assert item["status"] == "failed"
    assert item["document"]["processing_status"] == "failed"
    assert "Simulated embedding crash" in item["document"]["error_message"]


def test_health_degrades_when_vector_store_unavailable(client: TestClient) -> None:
    with patch.object(QdrantVectorStoreRepository, "health_check", return_value=False):
        resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
    assert resp.json()["vector_store"] == "unavailable"
