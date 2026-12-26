# DocuMind — Complete QA Audit Report

**Audit Date:** 2026-12-25  
**Scope:** End-to-end backend, API, database, Qdrant, native Ollama LLM, security, performance, and Streamlit frontend QA audit.  
**Git Status:** Local working tree only (no commits or pushes made).

---

## Executive Summary

DocuMind's core architecture, FastAPI backend, SQLite/Qdrant persistence, native macOS Ollama integration (`qwen2.5:3b-instruct`), citation validation, prompt-injection defense-in-depth, and redesigned Streamlit frontend are **solid and ready for a local macOS portfolio demonstration**.

During this audit:
- **105 automated pytest tests passed** (6 upstream warnings, `1.01 s`).
- **41/41 live HTTP API, DB, Qdrant, security, and RAG checks passed** against running FastAPI (`:8000`) and native Ollama (`:11434`).
- **5/5 interactive headless Streamlit `AppTest` pages passed** with real backend/Ollama interactions and zero exceptions/errors.
- **5 real bugs/issues (`BUG-QA-01` through `BUG-QA-05`) were discovered, fixed, and regression-tested** (including dangling `[S#]` tags inside abstention prose, Streamlit CORS warning, single-click destructive deletes, unbounded upload reads, and a deprecated Starlette status constant).
- **14/14 baseline evaluation JSON artifacts** remained bit-for-bit unchanged (verified via SHA-256).
- **Existing user data** (`5` documents, `151` chunks, `4` conversations, `22` messages, `1` collection, `5` files on disk) was backed up beforehand and verified completely intact with zero leaked QA test data and zero orphaned files/rows.

**Honest Blockers / Limitations:**
- **Real Chrome browser automation & screenshots:** `BLOCKED` — the `chrome_devtools` MCP server is not attached in this environment, and `playwright`, `selenium`, and `pyppeteer` are not installed. Interactive UI testing was completed via headless `streamlit.testing.v1.AppTest` instead of visual Chrome rendering.
- **Docker live container execution:** `BLOCKED` — Docker Desktop / Colima is not installed on this Mac (Docker files are statically verified via `test_deployment_config.py`).

---

## Environment

| Component | Observed Value |
| --- | --- |
| OS | macOS `26.7.3` (`BuildVersion 25G342`) |
| Architecture / Hardware | Apple Silicon `arm64` (MacBook Air M5, 16 GB RAM) |
| Python | `3.12.16` (`.venv`) |
| Backend | FastAPI + Uvicorn (`http://127.0.0.1:8000`, `17` OpenAPI routes) |
| Frontend | Streamlit (`http://127.0.0.1:8501`, `enableCORS=true`, `enableXsrfProtection=true`) |
| Relational DB | SQLite (`data/documind.db`, `journal_mode=wal`, SQLAlchemy `PRAGMA foreign_keys=ON`) |
| Vector Store | Qdrant (`local` persistent disk mode at `data/qdrant`) |
| Local LLM | Native macOS Ollama `0.40.21` (`qwen2.5:3b-instruct`, `357c53fb659c`, 1.9 GB, `keep_alive=10m`, `num_ctx=4096`) |
| Embedding Model | `BAAI/bge-small-en-v1.5` (384 dims, MPS) |
| Reranker (optional) | `BAAI/bge-reranker-base` (configured, optional) |
| Browser Automation | **Unavailable** (`chrome_devtools` MCP missing; no Playwright/Selenium/Pyppeteer) |
| Docker Runtime | **Not installed** on host |

---

## Feature Verification Matrix

| Feature | Test Performed | Result | Evidence | Remaining Issue |
| --- | --- | --- | --- | --- |
| **Dashboard** | Live `/health`, `/api/v1/chat/status`, headless `AppTest` KPI & table checks | `PASS` | `API Healthy`, `SQLite ok`, `Qdrant ok`, `Ollama ready`, `151` chunks, 3 tables rendered, `0` errors | Visual Chrome screenshot `BLOCKED` |
| **Document Library — Collections** | API CRUD, duplicate (`409`), blank (`400`), missing (`404`), cascade delete (`204`→`404`), UI popover confirm | `PASS` | Live API checks + `1_Document_Library.py` `AppTest` (`exc=0, err=0`) | Visual popover check in real Chrome `BLOCKED` |
| **Document Library — Upload & Validation** | Multi-upload PDF/DOCX/TXT, duplicate, `.exe`, empty, whitespace, spoofed PDF/DOCX, missing XML, binary TXT, path traversal, corrupt PDF, oversized chunked read | `PASS` | All 13 upload/validation cases passed + `test_oversized_upload_rejected_incrementally` | Tesseract OCR binary not installed locally; DOCX tables not extracted |
| **Document Library — Search/Filter/Reprocess** | `AppTest` search `"transformer"` (`1/5`), clear (`5/5`), Type `"docx"` (`1/5`), live `POST /reprocess` (`19.4 ms`) | `PASS` | Live API + `AppTest` output | None |
| **AI Research Chat — Grounded Q&A & Citations** | Live PDF (`p. 1`), DOCX (`paragraph 2`, no page), TXT (`lines 3-4, paragraph 1`, no page), multi-turn follow-up, blank question (`422`), `AppTest` live ask | `PASS` | All 4 cited formats verified accurately without inventing page numbers | Chat uses dense retrieval (research service uses hybrid RRF) |
| **AI Research Chat — Abstention & Safety** | Unanswerable FIFA World Cup query, live prompt-injection TXT, reload persistence of `safety_flagged`/`safety_reasons` | `PASS` | After `BUG-QA-01` fix, abstention returned `status=insufficient, cites=0`, zero `[S#]` tags; injection flagged & persisted | Post-generation safety check is defense-in-depth, not immunity |
| **Research Analysis — Summarization** | Streamed NDJSON `AppTest` (`transformer_architecture_notes.pdf`), live DOCX & TXT, prior `ResearchPaper.pdf` fast (`11.68 s`) & thorough (`70.0 s`) | `PARTIAL` | Small PDF: `8/8` valid cites (`5.1 s` via AppTest); DOCX/TXT: `supported`, `1` valid cite each; `ResearchPaper.pdf` fast: `6` valid, `['S19','S20']` stripped | `qwen2.5:3b-instruct` occasionally omits or hallucinates labels on long multi-round merges (mitigated by validator/sanitizer) |
| **Research Analysis — Multi-Doc Comparison** | Live 2-doc comparison (`transformer_architecture_notes.pdf` vs `evaluation_methodology.txt`), single-doc rejection (`422`), absent dimension (`Cloud Pricing`) | `PASS` | Valid PDF/TXT citations, absent dimension marked `"Not specified in provided document."` | 3B model can be overly conservative on broad dimensions like `Research Objectives` |
| **Evaluation Center** | Headless `AppTest` across all 4 tabs & 5 dataframes; SHA-256 verification of 14 saved JSON artifacts | `PASS` | `0` exceptions/errors, zero `NaN`, all 14 hashes identical to baseline | Visual chart/table spacing check in real Chrome `BLOCKED` |
| **REST API & OpenAPI** | All 17 OpenAPI routes, `X-Request-ID` echo, CORS preflight (`evil.example.com` blocked), error JSON schema | `PASS` | `41/41` live audit checks passed; `openapi.json` & `/docs` HTTP `200` | None |
| **Database & Persistence** | Online backup, SQLite WAL check, orphan check (`chunks`, `docs`, `msgs`, disk files), local Qdrant persistence test | `PASS` | `journal_mode=wal`, `0` orphans across DB and `data/uploads/`, `test_qdrant_local_persistence_filtering_and_deletion` passed | Full live server kill/restart not performed on external PID 21171 |
| **Security & Reliability** | File signature, size limit (`BUG-QA-04`), path traversal, prompt injection, CORS (`BUG-QA-02`), zero stack traces in error JSON, frontend import isolation | `PASS` | All checks passed; Streamlit CORS warning eliminated | No user auth/login layer (local single-user research assistant) |
| **Real Chrome Visual Browser QA** | Attempted via `browser` subagent (`35d9dcee-...`) | `BLOCKED` | `chrome_devtools` MCP not attached; `playwright`/`selenium`/`pyppeteer` absent | Re-run when Chrome DevTools MCP or Playwright is available |
| **Docker Compose Deployment** | Static config tests (`test_deployment_config.py`) | `BLOCKED` | Dockerfiles and Compose validated statically; daemon not installed on Mac | Install Docker Desktop or Colima to execute live build/up |

---

## Automated Test Results

Executed with `.venv/bin/python -m pytest -q`:
- **Total collected:** `105`
- **Passed:** `105`
- **Failed:** `0`
- **Skipped:** `0`
- **Warnings:** `6` (upstream only: `1×` Starlette `httpx`/`httpx2` deprecation in `TestClient`, `5×` PyMuPDF SWIG `SwigPyPacked`/`SwigPyObject`/`swigvarlink`)
- **Execution time:** `1.01 s`

*(Baseline prior to QA was `103 passed`; `+2` regression tests added for `BUG-QA-01` and `BUG-QA-04`.)*

---

## Browser Testing

- **Real Chrome Browser Testing:** **BLOCKED**. The `browser` subagent reported that `chrome_devtools` MCP tools are not exposed in this environment (and `playwright`, `selenium`, and `pyppeteer` are not installed). **Zero browser screenshots were captured.**
- **Alternative Interactive Testing Performed (NOT visual browser testing):** Headless `streamlit.testing.v1.AppTest` against live FastAPI (`:8000`) and native Ollama (`:11434`):
  - `Dashboard` (`frontend/app.py`): `PASS` (3 steps: refresh button, 3 tables, `API Healthy` & `151` chunks KPI check).
  - `Document Library` (`frontend/pages/1_Document_Library.py`): `PASS` (3 steps: search `"transformer"`, clear, filter `"docx"`, plus post-fix popover render check).
  - `AI Research Chat` (`frontend/pages/2_AI_Research_Chat.py`): `PASS` (3 steps: chat input present, live Ollama question answered, temp conversation deleted).
  - `Research Analysis` (`frontend/pages/4_Research_Analysis.py`): `PASS` (2 steps: 2 tabs verified, streamed summary on `transformer_architecture_notes.pdf` → `status=supported, cites=8, invalid=[], 5115 ms`).
  - `Evaluation Center` (`frontend/pages/3_Evaluation_Center.py`): `PASS` (2 steps: 4 tabs verified, 5 dataframes with no `NaN`).

---

## API Testing

All **17 registered OpenAPI paths** were verified via `qa_api_audit.py` (**`41/41` passed**):
- `GET /health` (`200`, echoes `X-Request-ID`)
- `GET /openapi.json` (`200`) & `GET /docs` (`200`)
- `GET /api/v1/chat/status` (`200`, `reachable: true`)
- `POST/GET/DELETE /api/v1/collections` (`201`, `200`, `204`, `400` blank, `404` missing, `409` duplicate)
- `POST /api/v1/documents/upload` (`200` per-item status; rejected `.exe`, empty, whitespace, spoofed PDF/DOCX, missing XML, binary TXT, duplicates, corrupt PDF; sanitized `../../etc/evil.txt` → `evil.txt`)
- `GET /api/v1/documents`, `GET /api/v1/documents/{id}`, `GET /api/v1/documents/{id}/chunks`, `POST /api/v1/documents/{id}/reprocess`, `DELETE /api/v1/documents/{id}`
- `POST /api/v1/retrieval/search` (`dense`, `bm25`, `hybrid`, blank query `422`)
- `POST /api/v1/chat`, `GET /api/v1/conversations`, `GET/DELETE /api/v1/conversations/{id}`, `DELETE /api/v1/conversations/{id}/messages`
- `POST /api/v1/research/summarize`, `POST /api/v1/research/summarize/stream` (NDJSON), `POST /api/v1/research/compare` (`422` for `<2` docs)

---

## Bugs Found and Fixed

Summary (full details in [BUG_FIX_LOG.md](BUG_FIX_LOG.md)):
1. **`BUG-QA-01` (Medium):** Abstention answers left dangling `[S1], [S2], [S3].` markers in visible text when `citations == []`. Fixed with `strip_all_citations()` in `citation_validator.py`, `rag_generator.py`, and `research_service.py`. Verified live + regression test.
2. **`BUG-QA-02` (Low):** Streamlit logged a CORS security warning (`enableCORS=false`). Fixed in `.streamlit/config.toml` (`enableCORS=true` + explicit localhost `corsAllowedOrigins`). Verified clean startup log.
3. **`BUG-QA-03` (Medium):** Single-click destructive `Delete` buttons on collections and documents in `1_Document_Library.py`. Fixed with 2-step `st.popover("Delete")` confirmation. Verified via `AppTest`.
4. **`BUG-QA-04` (Low):** `POST /api/v1/documents/upload` buffered the full upload in memory before enforcing `max_upload_size_bytes`. Fixed with bounded 1 MiB chunked reader `_read_bounded_upload()`. Verified via regression test.
5. **`BUG-QA-05` (Low):** Deprecated `status.HTTP_422_UNPROCESSABLE_ENTITY` in `exceptions.py`. Updated to `status.HTTP_422_UNPROCESSABLE_CONTENT`.

---

## Performance Results (Apple Silicon M5, 16 GB RAM, Native Ollama `qwen2.5:3b-instruct`)

| Operation | Measured Latency | Conditions |
| --- | ---: | --- |
| `GET /health` | `4.72 ms` | Local HTTP |
| Upload + extract + chunk + embed (3 synthetic docs) | `554.71 ms` | Small PDF/DOCX/TXT (4 chunks total) |
| Reprocess TXT document | `19.40 ms` | 1 chunk |
| Dense retrieval (`bge-small-en-v1.5`, Qdrant local) | `13.66 ms` | Top-3 in temp collection |
| BM25 retrieval (`BM25Plus`) | `3.13 ms` | Top-3 in temp collection |
| Hybrid RRF retrieval | `8.40 ms` | Top-3 in temp collection |
| RAG Chat (`chat_pdf`, short PDF) | `789.50 ms` | Warm `qwen2.5:3b-instruct` (`100% GPU`) |
| Streamed Summary — `transformer_architecture_notes.pdf` (8 chunks) | `4.57–5.12 s` | `1` batch, `8/8` valid cites |
| Streamed Summary — `ResearchPaper.pdf` `fast` (18/123 chunks) | `11.68 s` | `2` map + `1` reduce, `6` valid cites (vs `>= 182.8 s` before fix) |
| Streamed Summary — `ResearchPaper.pdf` `thorough` (123/123 chunks) | `70.0 s` | `9` map + `2` tree-reduce, peak `llama-server` RSS ~`3.47 GB` |
| Multi-Document Comparison (2 docs, 4 dimensions) | `19.26 s` | Live Phase 6/Part D check |

---

## Security Audit

- **File type & magic-byte validation:** `PASS` (blocks `.exe`, spoofed PDFs, spoofed DOCX, missing `word/document.xml`, binary TXT, empty/whitespace TXT).
- **Upload size guard:** `PASS` (bounded chunked read added in `BUG-QA-04`).
- **Path traversal & filename sanitization:** `PASS` (`../../etc/evil.txt` → `evil.txt`; `LocalFileStorage._resolve_safe_path` blocks root escape).
- **CORS:** `PASS` (backend rejects disallowed origins `https://evil.example.com`; Streamlit now sets `enableCORS=true` with explicit localhost origins).
- **Prompt-injection defense:** `PASS` (live injection TXT triggered `safety_flagged=True`, `reasons=['forced_token_echo', 'suspicious_sentinel_output']`, returned safe abstention with `0` citations, and persisted safety flags across conversation reload). *Limitation: deterministic post-generation checks are defense-in-depth, not immunity.*
- **Error leakage:** `PASS` (structured `{error: {code, message, request_id}}` JSON; no Python stack traces exposed).
- **Secrets hygiene:** `PASS` (`.env` gitignored; zero API keys committed).
- **Frontend isolation:** `PASS` (`test_frontend_has_zero_backend_or_ai_engine_imports`).

---

## Remaining Issues

1. **Real Chrome visual QA & screenshots (`BLOCKED`):** Attach `chrome_devtools` MCP or install Playwright to capture desktop/laptop screenshots and verify CSS contrast/overflow visually.
2. **Live Docker Compose verification (`BLOCKED`):** Install Docker Desktop or Colima and run `docker compose up --build -d`.
3. **3B model citation consistency on very long docs:** `qwen2.5:3b-instruct` occasionally omits or hallucinates labels on long multi-round summaries (invalid labels are automatically stripped and flagged `partial`).
4. **Optional enhancements (out of scope):** Tesseract OCR binary, DOCX table extraction, authentication/multi-user isolation, switching chat default from dense to hybrid RRF if benchmarked better on a larger corpus.

---

## Final Readiness Assessment

- **Functional completeness:** Strong — core upload, extraction, chunking, embeddings, Qdrant, dense/BM25/hybrid retrieval, grounded chat, citations, summarization, comparison, and evaluation viewer all work.
- **UI quality:** Redesigned cleanly and passes all headless `AppTest` checks; visual confirmation in Chrome remains `BLOCKED`.
- **Backend reliability:** Strong (`41/41` live API audit checks, `0` orphans, clean error JSON, WAL enabled).
- **RAG & Citation reliability:** Strong on single-turn/short docs (`8/8` valid PDF cites, clean abstention after `BUG-QA-01`); minor 3B variance on long summaries mitigated by validation/sanitization.
- **Data persistence:** Verified SQLite WAL + online backup + zero orphans + Qdrant local persistence unit/integration tests.
- **Security:** Solid local-app posture (magic-byte validation, bounded uploads, path-traversal protection, CORS, prompt-injection defense-in-depth, delete confirmations).
- **Performance:** Fast on Apple M5 (`<15 ms` retrieval, `~0.8–5 s` chat/short summary, `~12 s` large-PDF fast summary).
- **Testing coverage:** Strong (`105 passed` unit/API/integration + `41/41` live API audit + `5/5` interactive `AppTest`).
- **Demonstration readiness:** **YES — Ready for local macOS portfolio demonstration.** *(Before deploying remotely/publicly, add authentication, run Docker Compose verification, and complete a real-browser visual pass.)*
