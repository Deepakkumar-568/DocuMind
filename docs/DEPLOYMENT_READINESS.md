# DocuMind — Deployment Readiness Assessment

**Date:** 2026-12-29
**Host Environment:** macOS `26.7.3` (Apple Silicon M5 `arm64`, 16 GB RAM), Docker Desktop `29.10.2` (Compose `v5.8.1`), native Ollama `0.40.21` (`qwen2.5:3b-instruct`).

---

## 1. Local macOS Native Deployment (Portfolio Demo)

**Status:** **READY**

- Native SQLite DB (`data/documind.db`, WAL), Qdrant local disk (`data/qdrant`), uploaded files (`data/uploads`), and all **14/14** evaluation JSON artifacts are completely untouched and intact (`5` docs, `151` chunks, `4` conversations, `22` messages, `5` files on disk).
- Automated suite: `105 passed, 6 warnings in 1.01 s` (upstream warnings only).

---

## 2. Containerized Docker Compose Deployment

**Status:** **VERIFIED LIVE (`13/13` E2E checks passed + Chrome DevTools MCP pass)**

### Build & Image Optimization Fix
- During initial build on `linux/arm64`, PyPI's default `torch` wheel pulled multi-GB `nvidia-*-cu13` CUDA packages inside the CPU-only container, causing a read timeout.
- Fixed [Dockerfile](file:///Users/deepakkumar/DocuMind/Dockerfile) to install CPU-only PyTorch (`torch-2.16.0+cpu`, 175 MB) from `https://download.pytorch.org/whl/cpu` first, plus `--default-timeout=300 --retries=10` (also added to [Dockerfile.frontend](file:///Users/deepakkumar/DocuMind/Dockerfile.frontend)).
- Resulting image sizes: `documind-backend` (`2.19 GB` / `472 MB` compressed), `documind-frontend` (`853 MB` / `189 MB` compressed), `qdrant/qdrant:v1.13.4` (`291 MB` / `75.8 MB` compressed).

### Verified Runtime Topology (Isolated from Native App)
| Service | Container | Host URL | Internal URL | Volume | Status |
| --- | --- | --- | --- | --- | --- |
| Qdrant | `documind-qdrant` | `http://127.0.0.1:6333` | `http://qdrant:6333` | `documind_qdrant_data` | `healthy` |
| Backend | `documind-backend` | `http://127.0.0.1:8001` | `http://backend:8000` | `documind_documind_data`, `documind_hf_cache`, `./evaluation:ro` | `healthy` |
| Frontend | `documind-frontend` | `http://127.0.0.1:8502` | `http://frontend:8501` | `./evaluation:ro` | `healthy` |
| Ollama | Native macOS | `http://127.0.0.1:11434` | `http://host.docker.internal:11434` | Native | `reachable: true` |

*(Native `./data` is never mounted into Docker.)*

### Verified Live E2E Checks (`13/13` PASSED)
- Collection creation & upload of all 3 sample documents (`19` chunks, cold CPU `BAAI/bge-small-en-v1.5` download in `33.47 s` cached to `documind_hf_cache`).
- Remote Qdrant vector count matches SQLite (`19 == 19`).
- Dense (`44.3 ms`), BM25 (`3.4 ms`), and Hybrid RRF (`30.4 ms`) retrieval all rank `transformer_architecture_notes.pdf` #1.
- Grounded RAG chat via native Ollama (`status=supported`, `[S1] p. 1, 2. Scaled Dot-Product Attention`, `3062.0 ms`).
- Unanswerable abstention (`status=insufficient`, zero `[S#]` markers).
- Streamed summarization (`events=['plan', 'batch', 'done']`, `status=supported`, `8` valid citations, `5.4 s`).
- Multi-document comparison (`2` rows, `5.55 s`).
- Non-destructive `docker compose restart` persistence verified: `docs=3`, `conversation msgs=2`, `qdrant points=19`, `search_hits=3`, all containers returned `healthy`.

### Chrome DevTools MCP Browser Checks (`http://127.0.0.1:8502`)
- **Visited & screenshot-verified all 5 pages:** Dashboard (`/`), Document Library (`/Document_Library`), AI Research Chat (`/AI_Research_Chat`), Research Analysis (`/Research_Analysis` — live streamed `evaluation_methodology.txt` summary completed in `5.0 s` with `5/5` valid TXT citations!), and Evaluation Center (`/Evaluation_Center` — real saved E1–E5 table rendered cleanly).
- **Console / Network:** `0` JS errors, `0` console warnings, `46/46` initial network requests HTTP `200` (only standard Streamlit DOM a11y DevTools notices).

---

## 3. Remaining Minor Issues / Production Gaps

- **Qdrant compatibility warning (`qdrant-client 1.21.0` vs `qdrant/qdrant:v1.13.4`):** Official Qdrant policy requires client and server versions to stay within `±1` minor version (current gap is 8 minor versions). `qdrant/qdrant:v1.21.0` exists on Docker Hub, though runtime upsert/search/persistence checks succeeded on `v1.13.4`. Do not jump the populated `v1.13.4` volume blindly across 8 minor versions; upgrade to `qdrant/qdrant:v1.21.0` on a fresh Docker volume and re-index sample documents (and consider pinning `qdrant-client>=1.21.0,<1.22.0`).
- **Sidebar & upload limit polish (resolved):** First sidebar navigation link now reads **`Dashboard`** (via `showSidebarNavigation = false` and `st.page_link`), and `.streamlit/config.toml` sets `maxUploadSize = 25` (verified live as `25MB per file`).
- **Production hardening gaps (before public/multi-user deployment):** No authentication/authorization/multi-tenant isolation, no rate limiting, Tesseract OCR binary not installed, DOCX tables not extracted, and post-generation prompt-injection checks are defense-in-depth rather than complete immunity.
