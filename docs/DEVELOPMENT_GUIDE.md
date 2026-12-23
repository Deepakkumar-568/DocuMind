# DocuMind Development Guide & Phase Plan

> **Phase:** Phase 0 — Architecture & Planning

---

## 1. Inspected Environment Snapshot (2026-12-23)

| Component | Detected Value | Status / Action Needed |
| --- | --- | --- |
| **Hardware** | Apple M5, ARM64 (`arm64`), 16 GB unified memory | Great for local RAG & 3B–4B quantized Ollama models |
| **Disk Free** | 342 GiB / 460 GiB | Plenty of space for venv, models, Qdrant, and test docs |
| **OS** | macOS 26.7.3 (Build 25G342) | Supported |
| **System Python** | `/usr/bin/python3` → **Python 3.9.6** | **Too old.** Install Python 3.12 (recommended) via Homebrew in Phase 1 |
| **Python 3.11 / 3.12 / 3.13** | Not found on `PATH` | Run `brew install python@3.12` before creating `.venv` |
| **Homebrew** | `/opt/homebrew/bin/brew` | Installed |
| **Git** | `2.50.1` (Apple Git-155) | Installed; repo not initialized yet |
| **Ollama** | `/usr/local/bin/ollama` (`0.40.21`), `Ollama.app` present | Installed (native macOS). Verify server & pull model in Phase 4 |
| **Docker** | Not found | Needed for Dockerized Qdrant & Phase 8 Compose (see risk below) |
| **Tesseract OCR** | Not found | Optional; install via `brew install tesseract` when testing scanned PDFs |
| **Workspace** | `/Users/deepakkumar/DocuMind` (empty before Phase 0 docs) | Ready |

---

## 2. Dependency & Compatibility Risks (macOS ARM64)

| Risk | Why It Matters | Mitigation |
| --- | --- | --- |
| **System Python 3.9.6** | FastAPI/Pydantic/PyTorch/Ragas/Hugging Face libraries drop or lag on 3.9; wheels and typing features break. | Install **Python 3.12** via Homebrew (`brew install python@3.12`) and create a dedicated `.venv`. Avoid 3.13/3.14 until all ML/Ragas wheels are verified stable. |
| **Unnecessary CUDA packages** | macOS ARM64 has no CUDA; pulling CUDA wheels bloats installs or fails completely. | Install standard PyPI `torch` ARM64 wheel (supports CPU + Apple Silicon MPS automatically). Pin CPU-safe/ARM64-safe packages only. |
| **PyTorch + Apple MPS quirks** | Some transformer/sentence-transformer ops occasionally hit MPS memory or float issues on newer macOS versions. | Default to configurable `EMBEDDING_DEVICE` (`cpu` or `mps`, default `auto` with clean fallback to `cpu`). Benchmark both in Phase 3. |
| **Docker not installed** | Qdrant server & Phase 8 Compose require Docker Desktop (or Colima). | Keep Qdrant behind `VectorStoreRepository`. Use **Qdrant local on-disk mode** (`QdrantClient(path=...)`) if Docker is not yet installed during Phase 3, and switch seamlessly to Docker Qdrant (`http://localhost:6333`) once Docker is installed before Phase 8. |
| **Tesseract OCR missing** | Scanned PDFs yield no text without OCR. | Keep `pytesseract` + `Pillow` optional and lazily imported; fail gracefully with clear message when `tesseract` binary is absent. |
| **16 GB Unified Memory budget** | Running macOS + IDE + Ollama (`Qwen2.5 3B` ~2–2.5 GB) + `bge-small-en-v1.5` (~133 MB) + optional `bge-reranker-base` (~1.1 GB) + Qdrant shares 16 GB RAM. | Keep reranker **lazy-loaded and optional** (`ENABLE_RERANKER=false` by default in dev); use `Qwen2.5 3B Instruct` (4-bit quantized default in Ollama). Avoid loading huge embedding models simultaneously. |
| **Ragas dependency bloat** | Ragas pulls in heavy transitive dependencies (`langchain*`, `datasets`, `pyarrow`) that can conflict with pinned versions. | Install Ragas in **Phase 7** (or optional `requirements-eval.txt`) after verifying compatibility with Python 3.12, and keep custom retrieval metrics (`Recall@K`, `Precision@K`, `MRR`) completely dependency-free. |
| **macOS `psycopg` / `lxml` builds** | Native C libraries can fail to compile if headers are missing. | Stick to SQLite initially; add `psycopg[binary]` only when PostgreSQL is explicitly enabled. |

---

## 3. Planned Directory Structure

Folders and files will be created **incrementally per phase** (no empty placeholder files):

```text
DocuMind/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── core/               # config.py, logging.py, exceptions.py
│   │   ├── api/                # routes/ (documents, collections, chat, research, evaluation), dependencies.py
│   │   ├── domain/             # entities/, interfaces/, exceptions.py
│   │   ├── application/        # services/, schemas/
│   │   ├── infrastructure/     # database/, storage/, vector_store/, external_services/
│   │   ├── ai_engine/          # extraction/, preprocessing/, chunking/, embeddings/, retrieval/, reranking/, generation/, prompts/, evaluation/
│   │   └── utils/
│   └── tests/
│       ├── unit/
│       ├── integration/
│       └── api/
├── frontend/
│   ├── app.py
│   ├── pages/
│   ├── components/
│   └── utils/
├── data/
│   ├── uploads/                # gitignored
│   ├── processed/              # gitignored
│   └── sample_documents/       # non-sensitive test corpus
├── evaluation/
│   ├── datasets/
│   ├── results/
│   └── reports/
├── scripts/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── RAG_PIPELINE.md
│   ├── API_REFERENCE.md        # created in Phase 1/2
│   ├── DATABASE_SCHEMA.md      # created in Phase 1/2
│   ├── TROUBLESHOOTING.md      # created as issues arise
│   └── DEVELOPMENT_GUIDE.md
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 4. Minimum Viable Product (MVP) Definition

DocuMind's **MVP** is complete at the end of **Phase 5** when a user can:
1. Upload multiple PDF, DOCX, and TXT files into collections with duplicate detection and processing status tracking.
2. Extract text preserving exact source structure (PDF pages, DOCX/TXT headings & paragraphs/lines).
3. Chunk text using `BAAI/bge-small-en-v1.5`'s real tokenizer within the 512-token limit (target 350–400, overlap 50–75).
4. Embed and store vectors in Qdrant with full source metadata.
5. Perform filtered semantic retrieval and evaluate baseline `Recall@K`, `Precision@K`, and `MRR` on a curated 30–50 question dataset.
6. Ask questions (including follow-ups) against selected documents using native macOS Ollama (`Qwen2.5 3B Instruct`), receiving grounded answers with validated, source-specific citations and proper refusal on unanswerable questions.
7. Delete documents cleanly (relational DB + files + vectors).
8. Interact through a clean Streamlit interface (Dashboard, Document Library, AI Research Chat).

**Post-MVP (Phases 6–8):** Summarization, multi-document comparison, BM25, hybrid retrieval (RRF), cross-encoder reranking, full Ragas + latency experiment reports, and Docker Compose deployment wired to native macOS Ollama.

---

## 5. Phased Implementation Plan

| Phase | Scope | Verification Gate |
| --- | --- | --- |
| **Phase 0** | Inspect workspace/environment, design architecture, write planning docs | Complete |
| **Phase 1** | Python 3.12 `.venv`, FastAPI skeleton, `config.py`, logging, exceptions, `/health`, SQLite base, `VectorStoreRepository` interface, initial tests | Complete (11/11 passed) |
| **Phase 2** | Collections & document upload/list/delete/reprocess, PDF/DOCX/TXT extractors (+ optional OCR fallback), preprocessing, tokenizer-aware chunker, sample corpus, 36-question eval dataset | Complete (35/35 passed) |
| **Phase 3** | `EmbeddingProvider` (`bge-small-en-v1.5`), persistent local `QdrantVectorStoreRepository`, ingestion/delete vector sync, semantic search API, custom `Recall@K`/`Precision@K`/`MRR` runner, Experiment E1 | Complete (43/43 passed) |
| **Phase 4** | Native macOS Ollama `LLMProvider`, untrusted-context prompts, citation validator, safety safeguard, `RAGGenerator`, conversations DB, `/api/v1/chat`, live evals | Complete (67/67 passed) |
| **Phase 5** | Enterprise Streamlit UI: Dashboard, Document Library, AI Research Chat, Citation Viewer, Evaluation Center, safety-flag persistence follow-up | Complete (75/75 + follow-up in Phase 6 suite) |
| **Phase 6** | Hierarchical summarization, multi-document comparison (fixed & re-verified), BM25+, Hybrid RRF, optional `bge-reranker-base`, Research Analysis page, BM25/E3/E4/E5 experiments | Complete (85/85 passed) |
| **Phase 7** | Ragas compatibility audit (`skipped_incompatible`), Context Precision@5, Reference Token F1, Embedding Relevancy, Heuristic Faithfulness, Automated Local LLM-Judge, stage-level latency benchmark | Complete (92/92 passed) |
| **Phase 8** *(current)* | Inline invalid-citation sanitization, production Dockerfiles + `docker-compose.yml` + `.dockerignore`, lean backend/frontend requirements, security & docs finalization, live native E2E verification | Complete *(Docker daemon not installed on host — awaiting review)* |

---

## 6. Phase 1 Setup Commands (Completed)

```bash
brew install python@3.12
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest
```

Decision locked for Phases 3–7: `QDRANT_MODE=local` (persistent on-disk storage in `./data/qdrant`) behind `backend/app/domain/interfaces/vector_store.py`. Dockerize Qdrant and backend in Phase 8.
