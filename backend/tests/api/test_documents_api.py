"""API & integration tests for collection and document ingestion endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample_documents"


def _create_collection(client: TestClient, name: str = "Research Papers") -> str:
    resp = client.post("/api/v1/collections", json={"name": name, "description": "Test set"})
    assert resp.status_code == 201
    return resp.json()["collection_id"]


def test_collections_crud_and_duplicate_rejection(client: TestClient) -> None:
    col_id = _create_collection(client, "NLP")

    dup = client.post("/api/v1/collections", json={"name": "NLP"})
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "duplicate_entity"

    listed = client.get("/api/v1/collections")
    assert listed.status_code == 200
    assert any(c["collection_id"] == col_id for c in listed.json())

    deleted = client.delete(f"/api/v1/collections/{col_id}")
    assert deleted.status_code == 204

    missing = client.get(f"/api/v1/collections/{col_id}")
    assert missing.status_code == 404


def test_multi_upload_pdf_docx_txt_chunks_and_cleanup(client: TestClient) -> None:
    col_id = _create_collection(client)

    pdf_bytes = (SAMPLE_DIR / "transformer_architecture_notes.pdf").read_bytes()
    docx_bytes = (SAMPLE_DIR / "rag_systems_overview.docx").read_bytes()
    txt_bytes = (SAMPLE_DIR / "evaluation_methodology.txt").read_bytes()

    upload_resp = client.post(
        "/api/v1/documents/upload",
        data={"collection_id": col_id},
        files=[
            ("files", ("transformer_architecture_notes.pdf", pdf_bytes, "application/pdf")),
            (
                "files",
                (
                    "rag_systems_overview.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            ),
            ("files", ("evaluation_methodology.txt", txt_bytes, "text/plain")),
        ],
    )
    assert upload_resp.status_code == 200
    payload = upload_resp.json()
    assert payload["uploaded_count"] == 3
    assert payload["failed_count"] == 0

    docs_by_type = {}
    for item in payload["results"]:
        doc = item["document"]
        assert doc["processing_status"] == "completed"
        assert doc["chunk_count"] > 0
        # Ensure internal filesystem paths / storage keys are never leaked.
        assert "storage_key" not in doc
        assert "/Users/" not in str(doc)
        docs_by_type[doc["file_type"]] = doc

    # Verify source-specific citation metadata per file type.
    pdf_chunks = client.get(f"/api/v1/documents/{docs_by_type['pdf']['document_id']}/chunks").json()
    assert all("page_number" in c["source_location"] for c in pdf_chunks)

    docx_chunks = client.get(f"/api/v1/documents/{docs_by_type['docx']['document_id']}/chunks").json()
    assert all("page_number" not in c["source_location"] for c in docx_chunks)
    assert all("paragraph_index" in c["source_location"] for c in docx_chunks)

    txt_chunks = client.get(f"/api/v1/documents/{docs_by_type['txt']['document_id']}/chunks").json()
    assert all("page_number" not in c["source_location"] for c in txt_chunks)
    assert all("line_range" in c["source_location"] for c in txt_chunks)

    # Duplicate upload in the same collection is rejected gracefully.
    dup_resp = client.post(
        "/api/v1/documents/upload",
        data={"collection_id": col_id},
        files=[("files", ("evaluation_methodology.txt", txt_bytes, "text/plain"))],
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["uploaded_count"] == 0
    assert dup_resp.json()["failed_count"] == 1
    assert dup_resp.json()["results"][0]["error_code"] == "duplicate_document"

    # Filtering by collection and status works.
    listed = client.get(f"/api/v1/documents?collection_id={col_id}&status=completed")
    assert listed.status_code == 200
    assert len(listed.json()) == 3

    # Reprocessing preserves completed status and chunks.
    reproc = client.post(f"/api/v1/documents/{docs_by_type['txt']['document_id']}/reprocess")
    assert reproc.status_code == 200
    assert reproc.json()["processing_status"] == "completed"
    assert reproc.json()["chunk_count"] == docs_by_type["txt"]["chunk_count"]

    # Deleting a document removes its record and cascades to chunks.
    txt_id = docs_by_type["txt"]["document_id"]
    del_resp = client.delete(f"/api/v1/documents/{txt_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/v1/documents/{txt_id}").status_code == 404
    assert client.get(f"/api/v1/documents/{txt_id}/chunks").status_code == 404


def test_upload_invalid_files_and_missing_collection(client: TestClient) -> None:
    missing_col = client.post(
        "/api/v1/documents/upload",
        data={"collection_id": "does-not-exist"},
        files=[("files", ("a.txt", b"hello", "text/plain"))],
    )
    assert missing_col.status_code == 404

    col_id = _create_collection(client, "Validation")
    resp = client.post(
        "/api/v1/documents/upload",
        data={"collection_id": col_id},
        files=[
            ("files", ("malware.exe", b"MZ123", "application/octet-stream")),
            ("files", ("spoofed.pdf", b"not a real pdf", "application/pdf")),
            ("files", ("empty.txt", b"", "text/plain")),
        ],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["uploaded_count"] == 0
    assert data["failed_count"] == 3
    codes = {r["filename"]: r["error_code"] for r in data["results"]}
    assert codes["malware.exe"] == "unsupported_file_type"
    assert codes["spoofed.pdf"] == "invalid_file_content"
    assert codes["empty.txt"] == "empty_file"


def test_corrupt_pdf_with_valid_header_marks_document_failed(client: TestClient) -> None:
    col_id = _create_collection(client, "Corrupt")
    resp = client.post(
        "/api/v1/documents/upload",
        data={"collection_id": col_id},
        files=[("files", ("broken.pdf", b"%PDF-1.4\nnot valid structure", "application/pdf"))],
    )
    assert resp.status_code == 200
    item = resp.json()["results"][0]
    assert item["status"] == "failed"
    assert item["document"]["processing_status"] == "failed"
    assert item["document"]["error_message"]


def test_oversized_upload_rejected_incrementally(client: TestClient) -> None:
    """Regression test for BUG-QA-04: bounded chunked reader enforces max_upload_size_bytes."""
    from app.api.dependencies import get_app_settings

    col_id = _create_collection(client, "SizeLimit")
    orig_settings = client.app.state.settings
    small_settings = orig_settings.model_copy(update={"max_upload_size_mb": 1})
    client.app.dependency_overrides[get_app_settings] = lambda: small_settings
    try:
        too_big = b"A" * (1024 * 1024 + 512)
        resp = client.post(
            "/api/v1/documents/upload",
            data={"collection_id": col_id},
            files=[("files", ("huge.txt", too_big, "text/plain"))],
        )
    finally:
        client.app.dependency_overrides.pop(get_app_settings, None)

    assert resp.status_code == 200
    item = resp.json()["results"][0]
    assert item["status"] == "failed"
    assert item["error_code"] == "file_too_large"
