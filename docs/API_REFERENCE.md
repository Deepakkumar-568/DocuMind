# DocuMind API Reference

> **Current Phase:** Phase 8 — Deployment & Finalization (all MVP + Phase 6–8 endpoints implemented)  
> Interactive OpenAPI docs are available when running the backend at `/docs` (Swagger UI) and `/redoc`.

---

## Common Conventions

- **Request tracing:** Every response includes `X-Request-ID`.
- **Error format:**
```json
{
  "error": {
    "code": "not_found | duplicate_entity | validation_error | domain_error | service_unavailable | internal_error",
    "message": "Human-readable error description",
    "request_id": "..."
  }
}
```
- **Security:** Internal filesystem paths and opaque `storage_key` values are **never** exposed in API responses.

---

## Health

### `GET /health`
Returns backend status, version, environment, database connectivity (`ok` | `unavailable`), `vector_store` connectivity (`ok` | `unavailable`), `vector_store_mode` (`local` | `remote`), and configured `ollama_base_url`. Returns `503` when either SQLite/PostgreSQL or Qdrant is unavailable.

---

## Collections (`/api/v1/collections`)

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `POST` | `/api/v1/collections` | Create a collection (`name`, optional `description`) | `201`, `409` duplicate name, `422` validation |
| `GET` | `/api/v1/collections` | List all collections | `200` |
| `GET` | `/api/v1/collections/{collection_id}` | Get one collection | `200`, `404` |
| `DELETE` | `/api/v1/collections/{collection_id}` | Delete collection, cascade documents/chunks & stored files | `204`, `404` |

---

## Documents (`/api/v1/documents`)

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `POST` | `/api/v1/documents/upload` | Multipart upload (`collection_id`, `files`[]) for PDF/DOCX/TXT | `200` (per-item results), `404` bad collection |
| `GET` | `/api/v1/documents` | List documents (optional `?collection_id=...&status=...`) | `200` |
| `GET` | `/api/v1/documents/{document_id}` | Get document metadata and processing status | `200`, `404` |
| `GET` | `/api/v1/documents/{document_id}/chunks` | List ordered chunks and source-specific locations | `200`, `404` |
| `POST` | `/api/v1/documents/{document_id}/reprocess` | Retry extraction & chunking for an existing stored file | `200`, `404` |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete document, cascade chunks, remove stored file & vectors | `204`, `404` |

---

## Retrieval (`/api/v1/retrieval`)

### `POST /api/v1/retrieval/search`
Performs dense, BM25 (`BM25Plus`), or hybrid RRF retrieval (+ optional `BAAI/bge-reranker-base` cross-encoder reranking) with deduplication, filtering, and timing telemetry.

**Request body:**
```json
{
  "query": "Why does dot-product attention divide by sqrt(d_k)?",
  "top_k": 5,
  "strategy": "dense | bm25 | hybrid",
  "use_reranker": false,
  "collection_id": null,
  "document_ids": null,
  "score_threshold": null
}
```

**Response `200 OK`:**
Returns `query`, `strategy` (`"dense_vector"`), ranked `passages` (`rank`, `chunk_id`, `document_id`, `collection_id`, `text`, `score`, `source_location`), `retrieval_latency_ms`, and `debug` telemetry. Returns `422` for blank queries or invalid `top_k`.

---

## Grounded Chat & Conversations (`/api/v1`)

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `GET` | `/api/v1/chat/status` | Probe native Ollama reachability & active model | `200` |
| `POST` | `/api/v1/chat` | Ask a grounded question across documents with validated citations & history | `200`, `404` missing conversation, `422` blank question, `503` Ollama/Qdrant unavailable |
| `GET` | `/api/v1/conversations` | List conversations (newest activity first) | `200` |
| `GET` | `/api/v1/conversations/{conversation_id}` | Fetch conversation and chronological message transcript | `200`, `404` |
| `DELETE` | `/api/v1/conversations/{conversation_id}/messages` | Clear messages inside a conversation | `200`, `404` |
| `DELETE` | `/api/v1/conversations/{conversation_id}` | Delete a conversation and cascade-delete its messages | `204`, `404` |

### `POST /api/v1/chat` response fields
`conversation_id`, `message_id`, `answer`, `citations` (validated `[S#]` references with `location_text`, `source_location`, `snippet`, `score`), `retrieved_chunks`, `evidence_status` (`supported` | `partial` | `insufficient`), `model_name`, `invalid_citations`, `safety_flagged`, `safety_reasons`, `retrieval_latency_ms`, `generation_latency_ms`, `prompt_tokens`, `completion_tokens`.

*(Both `safety_flagged` and `safety_reasons` are persisted in `messages` and returned verbatim by `GET /api/v1/conversations/{conversation_id}`.)*

---

## Research Analysis (`/api/v1/research`)

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `POST` | `/api/v1/research/summarize` | Grounded single, multi-doc, section, findings, methodology, or limitations summary (`detail_level`: `auto` \| `fast` \| `thorough`, tokenizer-aware batching + sequential tree-reduce, full telemetry) | `200`, `404` missing doc, `422`, `503` |
| `POST` | `/api/v1/research/summarize/stream` | Same parameters as `/summarize`, streaming live NDJSON progress events (`plan`, `batch`, `reduce`, `done`, `error`) so UI displays real-time progress without false timeouts | `200` (`application/x-ndjson`) |
| `POST` | `/api/v1/research/compare` | Structured comparison table across 2+ docs with citations and explicit `"Not specified in provided document."` markers | `200`, `400` <2 distinct docs, `404`, `503` |

### `POST /api/v1/research/summarize` telemetry fields
`detail_level_used`, `total_chunks`, `chunks_summarized`, `batches_processed`, `used_hierarchical_map_reduce`, `reduce_rounds`, `prompt_tokens`, `completion_tokens`, `model_load_ms`, `generation_latency_ms`, `invalid_citations`, `safety_flagged`, `safety_reasons`.
