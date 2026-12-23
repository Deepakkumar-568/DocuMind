"""Integration tests against real persistent local Qdrant storage."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.domain.interfaces.vector_store import VectorRecord
from app.infrastructure.vector_store.qdrant_store import QdrantVectorStoreRepository


def test_qdrant_local_persistence_filtering_and_deletion(tmp_path: Path) -> None:
    qdrant_dir = str(tmp_path / "qdrant_local")
    store = QdrantVectorStoreRepository(
        mode="local",
        collection_name="test_chunks",
        local_path=qdrant_dir,
    )
    try:
        assert store.health_check() is True
        records = [
            VectorRecord("c1", "doc-a", "col-1", "Attention scales quadratically.", [1.0, 0.0, 0.0, 0.0], "m1", {"document_name": "a.pdf", "page_number": 1}),
            VectorRecord("c2", "doc-b", "col-1", "BM25 matches exact keywords.", [0.0, 1.0, 0.0, 0.0], "m1", {"document_name": "b.txt", "line_range": [1, 2]}),
            VectorRecord("c3", "doc-c", "col-2", "Unrelated collection note.", [0.9, 0.1, 0.0, 0.0], "m1", {"document_name": "c.docx", "paragraph_index": 3}),
        ]
        assert store.upsert(records) == 3
        assert store.count() == 3

        # Idempotent re-upsert updates rather than duplicating points.
        assert store.upsert([records[0]]) == 1
        assert store.count() == 3

        # Dimension mismatch rejected explicitly.
        with pytest.raises(ValueError, match="dimension mismatch"):
            store.upsert(
                [VectorRecord("bad", "doc-x", "col-1", "bad", [1.0, 0.0], "m1", {})]
            )
    finally:
        store.close()

    # Reopen from disk to verify persistence across restarts.
    reopened = QdrantVectorStoreRepository(
        mode="local",
        collection_name="test_chunks",
        local_path=qdrant_dir,
    )
    try:
        assert reopened.count() == 3

        # Filtered by collection_id excludes doc-c from col-2.
        col1_hits = reopened.search([1.0, 0.0, 0.0, 0.0], top_k=5, collection_id="col-1")
        assert [h.document_id for h in col1_hits] == ["doc-a", "doc-b"]
        assert col1_hits[0].metadata["page_number"] == 1

        # Filtered by document_ids returns only requested docs.
        docb_hits = reopened.search([0.0, 1.0, 0.0, 0.0], top_k=5, document_ids=["doc-b"])
        assert [h.document_id for h in docb_hits] == ["doc-b"]

        # Score threshold filters out orthogonal vectors.
        thresh_hits = reopened.search([1.0, 0.0, 0.0, 0.0], top_k=5, collection_id="col-1", score_threshold=0.5)
        assert [h.document_id for h in thresh_hits] == ["doc-a"]

        # Delete by document removes only doc-a.
        reopened.delete_by_document("doc-a")
        assert reopened.count() == 2

        # Delete by collection removes remaining col-1 vectors (doc-b).
        reopened.delete_by_collection("col-1")
        assert reopened.count() == 1
    finally:
        reopened.close()
