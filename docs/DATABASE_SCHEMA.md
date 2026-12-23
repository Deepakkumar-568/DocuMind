# DocuMind Database Schema

> **Current Phase:** Phase 2 — `collections`, `documents`, and `chunks` tables implemented in SQLAlchemy 2.0.  
> Embeddings live in Qdrant (`QDRANT_MODE=local`, `./data/qdrant`) starting in Phase 3.

---

## Implemented Tables (Phase 2)

```mermaid
erDiagram
    COLLECTIONS ||--o{ DOCUMENTS : contains
    DOCUMENTS ||--o{ CHUNKS : splits_into

    COLLECTIONS {
        string collection_id PK
        string name UK
        text description
        datetime created_at
    }
    DOCUMENTS {
        string document_id PK
        string collection_id FK
        string filename
        string storage_key UK
        string file_type
        string content_hash
        int size_bytes
        string processing_status
        int page_count
        int chunk_count
        text error_message
        datetime upload_timestamp
        datetime updated_at
    }
    CHUNKS {
        string chunk_id PK
        string document_id FK
        string collection_id
        int chunk_index
        text text
        int token_count
        int total_token_count
        string section_heading
        json source_location
    }
```

### Integrity & Constraints
- **SQLite Pragmas:** `PRAGMA foreign_keys=ON` and `PRAGMA journal_mode=WAL` are enabled on every connection.
- **Duplicate prevention:** `UNIQUE(collection_id, content_hash)` prevents re-uploading identical bytes into the same collection while still allowing the same file in a separate collection.
- **Safe cascades:** Deleting a `collection` cascades to `documents` and `chunks`; deleting a `document` cascades to `chunks`, while `DocumentService` also removes the stored file from `LocalFileStorage` (and invokes `vector_store.delete_by_document()` when wired in Phase 3).
- **Source-specific `source_location` JSON:**
  - PDF: `source_type`, `document_name`, `extraction_method`, `page_number`, optional `section_heading`.
  - DOCX: `source_type`, `document_name`, `extraction_method`, `paragraph_index`, optional `section_heading` *(never `page_number`)*.
  - TXT: `source_type`, `document_name`, `extraction_method`, `paragraph_index`, `line_range`, optional `section_heading` *(never `page_number`)*.

### Implemented Conversation Tables (Phases 4–5 Follow-up)
- **`conversations`**: `conversation_id` (PK), `title`, `created_at`, `updated_at`.
- **`messages`**: `message_id` (PK), `conversation_id` (FK → `conversations`, `ON DELETE CASCADE`), `role` (`user` | `assistant`), `content`, `citations` (JSON), `evidence_status`, `model_name`, `safety_flagged` (BOOLEAN), `safety_reasons` (JSON), `created_at`.
  - Safe additive SQLite migration runs automatically inside `DatabaseManager.init_db()` for existing local databases created before the safety columns were added.

### Planned Tables (Phase 7)
- `evaluations` (Phase 7)
- `users` (optional authentication)
