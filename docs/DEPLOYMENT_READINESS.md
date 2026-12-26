# DocuMind — Deployment Readiness Assessment

**Date:** 2026-12-25  
**Target Environment:** Local macOS (Apple Silicon M5, 16 GB RAM) + Native Ollama, with Docker Compose ready for future container execution.

---

## 1. Local macOS Native Deployment (Portfolio Demo)

**Status:** **READY**

- **Backend:** FastAPI + Uvicorn (`http://127.0.0.1:8000`) verified healthy (`SQLite WAL`, `Qdrant local`, `17` OpenAPI routes, `X-Request-ID`, restricted CORS).
- **Frontend:** Streamlit (`http://127.0.0.1:8501`) verified via interactive headless `AppTest` (`5/5` pages, `0` errors), hardened `enableCORS=true` with explicit localhost origins.
- **Local LLM:** Native macOS Ollama `0.40.21` running `qwen2.5:3b-instruct` (`100% GPU`, `keep_alive=10m`, `num_ctx=4096`).
- **Persistence:** SQLite online backup verified; `0` orphaned chunks/docs/messages/files; Qdrant local persistence verified by integration tests.
- **Baselines:** All `14/14` historical evaluation JSON artifacts unchanged (SHA-256 verified).
- **Test Suite:** `105 passed, 6 warnings in 1.01 s` (upstream warnings only).

---

## 2. Containerized Docker Compose Deployment

**Status:** **BLOCKED (Host Missing Docker Runtime)**

- `Dockerfile`, `Dockerfile.frontend`, `docker-compose.yml`, `.dockerignore`, `requirements-backend.txt`, and `requirements-frontend.txt` are authored and pass static tests (`test_deployment_config.py`).
- Docker Desktop / Colima is **not installed** on this Mac, so live `docker compose up --build` and `host.docker.internal:11434` container-to-host Ollama checks have **not** been executed yet.

**Verification Checklist Once Docker Is Installed:**
1. Keep Ollama running natively on macOS (`ollama serve` or Ollama.app).
2. Run `docker compose up --build -d`.
3. Verify `GET http://127.0.0.1:8000/health` reports `vector_store_mode: "remote"` and `status: "healthy"`.
4. Verify `GET http://127.0.0.1:8000/api/v1/chat/status` reaches native Ollama via `host.docker.internal:11434`.
5. Upload a synthetic doc, restart containers (`docker compose restart`), and confirm Qdrant + SQLite persistence.

---

## 3. Production Hardening Gaps (Before Public/Multi-User Deployment)

- No user authentication / authorization / multi-tenant isolation (designed as a private local research assistant).
- No rate limiting middleware.
- Tesseract OCR binary is not installed locally (scanned PDFs cannot use OCR fallback without installing it).
- DOCX tables are not extracted.
- Real Chrome visual screenshot pass remains `BLOCKED` in this environment.
- Prompt-injection post-generation safety check is defense-in-depth, not complete immunity (hard boundary remains zero arbitrary tool/code execution from uploaded text).
