"""BM25 lexical keyword retriever backed by persisted relational chunk text."""

from __future__ import annotations

import re
import time

from rank_bm25 import BM25Plus

from app.ai_engine.retrieval.semantic_retriever import (
    RetrievalResponse,
    RetrievedPassage,
    _normalize_for_dedup,
)
from app.domain.interfaces.repositories import ChunkRepository

# Preserves technical identifiers like bge-small-en-v1.5, d_k, recall@5, qwen2.5.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._@/-][a-z0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase and tokenize prose + technical terms for BM25 scoring."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Lexical BM25Okapi retriever complementing dense vector embeddings.

    Strong on exact identifiers, acronyms, model names, and hyperparameters
    that dense embeddings can occasionally smooth over.
    """

    def __init__(self, *, chunk_repo: ChunkRepository) -> None:
        self._chunks = chunk_repo

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> RetrievalResponse:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        start = time.perf_counter()
        chunks = self._chunks.list_filtered(
            collection_id=collection_id,
            document_ids=document_ids,
        )
        if not chunks:
            return RetrievalResponse(
                query=cleaned_query,
                strategy="bm25",
                passages=[],
                retrieval_latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                debug={"corpus_chunks": 0, "top_k": top_k},
            )

        tokenized_docs = [tokenize_for_bm25(c.text) for c in chunks]
        bm25 = BM25Plus(tokenized_docs)
        query_tokens = tokenize_for_bm25(cleaned_query)
        query_set = set(query_tokens)
        scores = bm25.get_scores(query_tokens) if query_tokens else [0.0] * len(chunks)

        ranked_indices = sorted(
            range(len(chunks)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )

        passages: list[RetrievedPassage] = []
        seen_texts: set[str] = set()
        duplicates_removed = 0

        for idx in ranked_indices:
            # Skip chunks with zero lexical overlap against the query (BM25Plus adds
            # a positive delta even for non-matching documents).
            if not query_set.intersection(tokenized_docs[idx]):
                continue
            score = float(scores[idx])
            if score_threshold is not None and score < score_threshold:
                continue
            chunk = chunks[idx]
            norm_text = _normalize_for_dedup(chunk.text)
            if norm_text in seen_texts:
                duplicates_removed += 1
                continue
            seen_texts.add(norm_text)
            passages.append(
                RetrievedPassage(
                    rank=len(passages) + 1,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    collection_id=chunk.collection_id,
                    text=chunk.text,
                    score=score,
                    source_location=chunk.to_source_location(),
                )
            )
            if len(passages) >= top_k:
                break

        total_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResponse(
            query=cleaned_query,
            strategy="bm25",
            passages=passages,
            retrieval_latency_ms=round(total_ms, 2),
            debug={
                "corpus_chunks": len(chunks),
                "query_tokens": len(query_tokens),
                "duplicates_removed": duplicates_removed,
                "top_k": top_k,
                "collection_id": collection_id,
                "document_ids": document_ids,
            },
        )
