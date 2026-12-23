"""Qdrant adapter implementing VectorStoreRepository for local disk or remote HTTP mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger
from app.domain.interfaces.vector_store import (
    VectorRecord,
    VectorSearchResult,
    VectorStoreRepository,
)

logger = get_logger(__name__)


def _point_id_for_chunk(chunk_id: str) -> str:
    """Derive a deterministic UUIDv5 point ID from `chunk_id`.

    Qdrant requires point IDs to be UUIDs or unsigned integers. Using UUIDv5
    keeps re-upserts idempotent while preserving the exact `chunk_id` string
    inside each point's payload.
    """
    return str(uuid5(NAMESPACE_URL, f"documind:chunk:{chunk_id}"))


class QdrantVectorStoreRepository(VectorStoreRepository):
    """Qdrant vector store supporting both local persistent disk and remote mode.

    - Phases 3–7 (`mode="local"`): persistent on-disk storage at `local_path` (no Docker).
    - Phase 8 (`mode="remote"`): containerized Qdrant server at `url`.
    """

    def __init__(
        self,
        *,
        mode: str = "local",
        collection_name: str = "documind_chunks",
        local_path: str = "./data/qdrant",
        url: str = "http://localhost:6333",
        timeout_seconds: int = 30,
    ) -> None:
        self._mode = mode
        self._collection_name = collection_name
        self._local_path = local_path
        self._url = url
        self._timeout_seconds = timeout_seconds
        self._client: QdrantClient | None = None
        self._expected_vector_size: int | None = None

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def mode(self) -> str:
        return self._mode

    def _get_client(self) -> QdrantClient:
        if self._client is not None:
            return self._client
        try:
            if self._mode == "local":
                Path(self._local_path).mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(Path(self._local_path)))
                logger.info("Opened local persistent Qdrant store at '%s'", self._local_path)
            elif self._mode == "remote":
                self._client = QdrantClient(url=self._url, timeout=self._timeout_seconds)
                logger.info("Connected to remote Qdrant server at '%s'", self._url)
            else:
                raise ValueError(f"Unsupported Qdrant mode: '{self._mode}'")
        except ValueError:
            raise
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Unable to initialize Qdrant ({self._mode}): {exc}"
            ) from exc
        return self._client

    def _read_collection_vector_size(self, client: QdrantClient) -> int | None:
        info = client.get_collection(self._collection_name)
        vectors_cfg = info.config.params.vectors
        if isinstance(vectors_cfg, VectorParams):
            return int(vectors_cfg.size)
        if isinstance(vectors_cfg, dict) and vectors_cfg:
            first = next(iter(vectors_cfg.values()))
            if hasattr(first, "size"):
                return int(first.size)
        return None

    def ensure_collection(self, vector_size: int) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size must be positive.")
        client = self._get_client()
        try:
            exists = client.collection_exists(self._collection_name)
            if not exists:
                client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
                logger.info(
                    "Created Qdrant collection '%s' (size=%d, distance=COSINE)",
                    self._collection_name,
                    vector_size,
                )
            else:
                existing_size = self._read_collection_vector_size(client)
                if existing_size is not None and existing_size != vector_size:
                    raise ValueError(
                        f"Qdrant collection '{self._collection_name}' dimension mismatch: "
                        f"existing={existing_size}, requested={vector_size}."
                    )
            self._expected_vector_size = vector_size
        except ValueError:
            raise
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Failed to ensure Qdrant collection '{self._collection_name}': {exc}"
            ) from exc

    def upsert(self, records: list[VectorRecord]) -> int:
        if not records:
            return 0

        vector_size = len(records[0].embedding)
        if vector_size == 0:
            raise ValueError("Embedding vectors cannot be empty.")
        for record in records:
            if len(record.embedding) != vector_size:
                raise ValueError(
                    f"Inconsistent embedding dimension for chunk '{record.chunk_id}': "
                    f"expected {vector_size}, got {len(record.embedding)}."
                )

        self.ensure_collection(vector_size)
        if self._expected_vector_size is not None and vector_size != self._expected_vector_size:
            raise ValueError(
                f"Vector dimension mismatch: expected {self._expected_vector_size}, got {vector_size}."
            )

        points = [
            PointStruct(
                id=_point_id_for_chunk(record.chunk_id),
                vector=record.embedding,
                payload={
                    "chunk_id": record.chunk_id,
                    "document_id": record.document_id,
                    "collection_id": record.collection_id,
                    "text": record.text,
                    "embedding_model": record.embedding_model,
                    "embedding_dim": len(record.embedding),
                    "source_location": record.metadata,
                },
            )
            for record in records
        ]

        client = self._get_client()
        try:
            client.upsert(collection_name=self._collection_name, points=points, wait=True)
        except Exception as exc:
            raise ServiceUnavailableError(f"Qdrant upsert failed: {exc}") from exc
        return len(points)

    def _build_filter(
        self,
        *,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> Filter | None:
        conditions: list[FieldCondition] = []
        if collection_id is not None:
            conditions.append(
                FieldCondition(key="collection_id", match=MatchValue(value=collection_id))
            )
        if document_ids:
            conditions.append(
                FieldCondition(key="document_id", match=MatchAny(any=document_ids))
            )
        return Filter(must=conditions) if conditions else None

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not query_embedding:
            raise ValueError("query_embedding cannot be empty.")

        client = self._get_client()
        try:
            if not client.collection_exists(self._collection_name):
                return []
            existing_size = self._read_collection_vector_size(client)
            if existing_size is not None and len(query_embedding) != existing_size:
                raise ValueError(
                    f"Query embedding dimension mismatch: collection={existing_size}, "
                    f"query={len(query_embedding)}."
                )

            query_filter = self._build_filter(
                collection_id=collection_id,
                document_ids=document_ids,
            )
            response = client.query_points(
                collection_name=self._collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
            )
        except ValueError:
            raise
        except Exception as exc:
            raise ServiceUnavailableError(f"Qdrant search failed: {exc}") from exc

        results: list[VectorSearchResult] = []
        for point in response.points:
            payload: dict[str, Any] = point.payload or {}
            metadata = payload.get("source_location")
            if not isinstance(metadata, dict):
                metadata = {}
            results.append(
                VectorSearchResult(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    document_id=str(payload.get("document_id", "")),
                    collection_id=str(payload.get("collection_id", "")),
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                    metadata={
                        **metadata,
                        "embedding_model": payload.get("embedding_model"),
                        "embedding_dim": payload.get("embedding_dim"),
                    },
                )
            )
        return results

    def delete_by_document(self, document_id: str) -> None:
        client = self._get_client()
        try:
            if not client.collection_exists(self._collection_name):
                return
            selector = FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                )
            )
            client.delete(
                collection_name=self._collection_name,
                points_selector=selector,
                wait=True,
            )
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Failed to delete vectors for document '{document_id}': {exc}"
            ) from exc

    def delete_by_collection(self, collection_id: str) -> None:
        client = self._get_client()
        try:
            if not client.collection_exists(self._collection_name):
                return
            selector = FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="collection_id",
                            match=MatchValue(value=collection_id),
                        )
                    ]
                )
            )
            client.delete(
                collection_name=self._collection_name,
                points_selector=selector,
                wait=True,
            )
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Failed to delete vectors for collection '{collection_id}': {exc}"
            ) from exc

    def count(self) -> int:
        """Return total number of vectors stored in the collection."""
        client = self._get_client()
        try:
            if not client.collection_exists(self._collection_name):
                return 0
            return int(client.count(collection_name=self._collection_name, exact=True).count)
        except Exception as exc:
            raise ServiceUnavailableError(f"Failed to count Qdrant vectors: {exc}") from exc

    def health_check(self) -> bool:
        try:
            client = self._get_client()
            client.get_collections()
            return True
        except Exception as exc:
            logger.error("Qdrant health check failed: %s", exc)
            return False

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                logger.warning("Error closing Qdrant client: %s", exc)
            finally:
                self._client = None
