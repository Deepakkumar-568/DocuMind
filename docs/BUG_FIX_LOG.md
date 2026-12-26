# DocuMind — QA Bug Fix Log

**Audit Date:** 2026-12-25  
All fixes are minimal, preserve the approved 6-layer architecture, and have been verified with regression tests and/or live execution.

---

## BUG-QA-01 — Dangling `[S#]` Citation Markers in Abstention Prose

- **Severity:** Medium
- **Affected Feature:** AI Research Chat (`RAGGenerator`) & Research Analysis (`ResearchService`)
- **Reproduction Steps:** Ask an unanswerable question against indexed documents (e.g., `"Who won the 2026 FIFA World Cup final?"`).
- **Expected Behavior:** `evidence_status="insufficient"`, `citations=[]`, and clean prose containing zero bracketed citation labels.
- **Actual Behavior:** `citations` was properly cleared to `[]`, but visible answer text still contained `'The provided documents do not contain enough information to answer the question. [S1], [S2], [S3].'`
- **Root Cause:** `strip_invalid_inline_citations()` only stripped labels absent from `source_map` (`validation.invalid_labels`), leaving valid-but-suppressed labels inside abstention responses.
- **Fix:** Added `strip_all_citations()` in [citation_validator.py](file:///Users/deepakkumar/DocuMind/backend/app/ai_engine/generation/citation_validator.py) and invoked it in [rag_generator.py](file:///Users/deepakkumar/DocuMind/backend/app/ai_engine/generation/rag_generator.py) and [research_service.py](file:///Users/deepakkumar/DocuMind/backend/app/application/services/research_service.py) whenever `validation.evidence_status == EvidenceStatus.INSUFFICIENT`.
- **Regression Test:** `test_abstention_strips_all_dangling_citation_markers` in [test_rag_prompts_and_citations.py](file:///Users/deepakkumar/DocuMind/backend/tests/unit/test_rag_prompts_and_citations.py) (`PASS`) + live `POST /api/v1/chat` verification (`status=insufficient, cites=0`, zero `[S#]` markers).

---

## BUG-QA-02 — Streamlit CORS Security Warning on Startup

- **Severity:** Low
- **Affected Feature:** Streamlit server configuration (`.streamlit/config.toml`)
- **Reproduction Steps:** Start Streamlit with `streamlit run frontend/app.py`.
- **Expected Behavior:** Clean startup with explicit origin restrictions and no CORS security warning.
- **Actual Behavior:** Streamlit logged a warning that `server.enableCORS=false` disables cross-origin limits for WebSockets.
- **Root Cause:** `enableCORS` was set to `false` in `.streamlit/config.toml`.
- **Fix:** Updated [.streamlit/config.toml](file:///Users/deepakkumar/DocuMind/.streamlit/config.toml) to `enableCORS = true` with `corsAllowedOrigins = ["http://127.0.0.1:8501", "http://localhost:8501"]`.
- **Verification:** Restarted Streamlit daemon; warning completely eliminated.

---

## BUG-QA-03 — Single-Click Destructive Delete Buttons in Document Library

- **Severity:** Medium
- **Affected Feature:** Document Library (`frontend/pages/1_Document_Library.py`)
- **Reproduction Steps:** Click `Delete` on a collection or document row.
- **Expected Behavior:** Confirmation step before permanently deleting DB records, chunks, stored files, and Qdrant vectors.
- **Actual Behavior:** Deletion executed immediately on a single click with no confirmation dialog.
- **Root Cause:** Raw `st.button("Delete")` triggered `client.delete_collection()` / `client.delete_document()` directly.
- **Fix:** Replaced single-click buttons in [1_Document_Library.py](file:///Users/deepakkumar/DocuMind/frontend/pages/1_Document_Library.py) with 2-step `st.popover("Delete", width="stretch")` confirmations showing a warning and `Confirm Delete` button.
- **Verification:** Headless `AppTest` on `1_Document_Library.py` passed (`exc=0, err=0`). *(Real Chrome click-through remains `BLOCKED`.)*

---

## BUG-QA-04 — Unbounded Upload Memory Read Before Size Validation

- **Severity:** Low
- **Affected Feature:** `POST /api/v1/documents/upload`
- **Reproduction Steps:** Upload a file larger than `MAX_UPLOAD_SIZE_MB`.
- **Expected Behavior:** Stop reading as soon as `max_upload_size_bytes` is exceeded and return `file_too_large`.
- **Actual Behavior:** `data = await upload.read()` buffered the entire upload in memory before `validate_upload()` checked `len(data)`.
- **Root Cause:** Single unbounded `await upload.read()` call in [documents.py](file:///Users/deepakkumar/DocuMind/backend/app/api/routes/documents.py).
- **Fix:** Added `_read_bounded_upload()` reading in `1 MiB` increments and raising `DocuMindError(413, "file_too_large")` immediately when exceeded.
- **Regression Test:** `test_oversized_upload_rejected_incrementally` in [test_documents_api.py](file:///Users/deepakkumar/DocuMind/backend/tests/api/test_documents_api.py) (`PASS`).

---

## BUG-QA-05 — Deprecated `HTTP_422_UNPROCESSABLE_ENTITY` Status Constant

- **Severity:** Low
- **Affected Feature:** Global validation exception handler ([exceptions.py](file:///Users/deepakkumar/DocuMind/backend/app/core/exceptions.py))
- **Root Cause:** Uses deprecated Starlette alias `HTTP_422_UNPROCESSABLE_ENTITY`.
- **Fix:** Replaced with `status.HTTP_422_UNPROCESSABLE_CONTENT` (matching `chat.py` and `retrieval.py`).
- **Verification:** Full `pytest` suite (`105 passed, 6 warnings in 1.01s`).
