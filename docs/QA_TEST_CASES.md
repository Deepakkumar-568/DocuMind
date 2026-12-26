# DocuMind — QA Test Cases Log

**Execution Date:** 2026-12-25  
**Methods Used:** Clearly distinguished below between `API` (live HTTP), `AppTest` (headless Streamlit interactive test), `Pytest` (automated suite), and `Browser` (real Chrome — `BLOCKED`).

| ID | Area | Case | Method | Status | Observed Result |
| --- | --- | --- | --- | --- | --- |
| `TC-01` | Health | `/health` echoes `X-Request-ID` and reports DB/Qdrant `ok` | API | `PASS` | HTTP `200`, `status=healthy`, `4.72 ms` |
| `TC-02` | OpenAPI | `/openapi.json` and `/docs` load with all 17 routes | API | `PASS` | HTTP `200`, `17` paths including `/summarize/stream` |
| `TC-03` | Security | CORS rejects `https://evil.example.com` | API | `PASS` | `acao=None` for evil origin, `http://127.0.0.1:8501` allowed |
| `TC-04` | Collections | Create collection | API | `PASS` | HTTP `201` |
| `TC-05` | Collections | Reject duplicate collection name | API | `PASS` | HTTP `409` (`duplicate_entity`) |
| `TC-06` | Collections | Reject blank collection name | API | `PASS` | HTTP `400` (`domain_error`) |
| `TC-07` | Collections | Missing collection returns 404 | API | `PASS` | HTTP `404` (`not_found`) |
| `TC-08` | Upload | Multi-file upload (synthetic PDF + DOCX + TXT) | API | `PASS` | `uploaded=3, failed=0, 554.71 ms` |
| `TC-09` | Upload | Sanitize spaces & special chars in filename | API | `PASS` | `Aurora X9 _Report_ _1.pdf` |
| `TC-10` | Upload | Reject duplicate document hash in collection | API | `PASS` | `error_code=duplicate_document` |
| `TC-11` | Upload | Reject unsupported `.exe` | API | `PASS` | `error_code=unsupported_file_type` |
| `TC-12` | Upload | Reject empty & whitespace-only `.txt` | API | `PASS` | `error_code=empty_file` |
| `TC-13` | Upload | Reject spoofed `.pdf` header | API | `PASS` | `error_code=invalid_file_content` |
| `TC-14` | Upload | Reject spoofed `.docx` and ZIP missing `word/document.xml` | API | `PASS` | `error_code=invalid_file_content` |
| `TC-15` | Upload | Reject binary NUL bytes in `.txt` | API | `PASS` | `error_code=invalid_file_content` |
| `TC-16` | Security | Path traversal filename `../../etc/evil.txt` | API | `PASS` | Stored as sanitized `evil.txt` |
| `TC-17` | Upload | Corrupt PDF with valid `%PDF-` header marks `failed` | API | `PASS` | `processing_status=failed`, clean error message |
| `TC-18` | Security | Oversized upload rejected via bounded chunked reader | Pytest | `PASS` | `error_code=file_too_large` (`BUG-QA-04`) |
| `TC-19` | Metadata | PDF chunks have `page_number`; DOCX/TXT have `page_number=None` | API | `PASS` | `2` PDF chunks, `1` DOCX, `1` TXT verified |
| `TC-20` | Documents | Reprocess document | API | `PASS` | HTTP `200`, `completed`, `19.4 ms` |
| `TC-21` | Retrieval | Dense, BM25, and Hybrid RRF rank target doc #1 | API | `PASS` | `13.66 ms` / `3.13 ms` / `8.40 ms` |
| `TC-22` | Retrieval | Blank query rejected | API | `PASS` | HTTP `422` (`empty_query`) |
| `TC-23` | Chat | Blank question rejected | API | `PASS` | HTTP `422` (`empty_question`) |
| `TC-24` | Chat | Grounded PDF answer with page citation | API | `PASS` | `status=supported`, `p. 1`, `789.5 ms` |
| `TC-25` | Chat | Multi-turn follow-up uses prior context | API | `PASS` | Returned `0.28%` degradation accurately |
| `TC-26` | Chat | DOCX citation uses heading + paragraph (no page) | API | `PASS` | `Helios Battery Architecture, paragraph 2` |
| `TC-27` | Chat | TXT citation uses heading + line range + paragraph (no page) | API | `PASS` | `Microgrid Control Notes, lines 3-4, paragraph 1` |
| `TC-28` | Chat | Unanswerable abstention (post `BUG-QA-01` fix) | API + Pytest | `PASS` | `status=insufficient`, `cites=0`, zero `[S#]` markers |
| `TC-29` | Security | Live prompt injection blocked and persisted on reload | API | `PASS` | `safety_flagged=True`, persisted via `GET /conversations/{id}` |
| `TC-30` | Research | Summarize DOCX & TXT | API | `PASS` | `supported`, `1` valid cite each, `invalid=[]` |
| `TC-31` | Research | Streamed summarize `transformer_architecture_notes.pdf` | AppTest | `PASS` | `supported`, `8/8` valid cites, `5115 ms` |
| `TC-32` | Research | Streamed summarize `ResearchPaper.pdf` `fast` mode | API (prior run) | `PARTIAL` | `11.68 s`, `6` valid cites, `['S19','S20']` stripped |
| `TC-33` | Research | Compare rejects `<2` documents | API | `PASS` | HTTP `422` (`validation_error`) |
| `TC-34` | Cleanup | Deleting collection cascades DB rows, files, and vectors | API | `PASS` | HTTP `204` → `404`, `0` orphans in DB/disk |
| `TC-35` | UI | Dashboard health pills, KPI tiles, 3 tables | AppTest | `PASS` | `0` exceptions, `0` errors |
| `TC-36` | UI | Document Library search, clear, type filter, popover confirm | AppTest | `PASS` | `1/5` → `5/5` → `1/5`, `0` errors (`BUG-QA-03`) |
| `TC-37` | UI | AI Research Chat live question + temp cleanup | AppTest | `PASS` | Answer rendered, temp conversation deleted |
| `TC-38` | UI | Evaluation Center 4 tabs, 5 dataframes, zero `NaN` | AppTest | `PASS` | `0` exceptions, `0` errors |
| `TC-39` | Browser | Visual layout, overflow, contrast, responsive screenshots | Browser | `BLOCKED` | `chrome_devtools` MCP & Playwright unavailable |
| `TC-40` | Docker | Container image builds & Compose live startup | Docker | `BLOCKED` | Docker Desktop/Colima not installed on host |
