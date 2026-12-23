# DocuMind

> **Status:** Phase 8 Complete — Native macOS deployment verified; Docker Compose files authored & validated *(Docker image build pending Docker installation on host)*

DocuMind is a private, modular AI document research assistant built with a clean 6-layer architecture and a direct Python Retrieval-Augmented Generation (RAG) pipeline—zero heavy orchestration frameworks (no LangChain, LlamaIndex, or LangGraph).

Users can upload **PDF**, **DOCX**, and **TXT** documents, search using dense vector embeddings, BM25 lexical matching, or hybrid RRF fusion (with optional cross-encoder reranking), ask grounded multi-turn questions with verified source-specific citations, generate hierarchical summaries, compare research papers, and inspect reproducible evaluation metrics.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Streamlit UI (:8501)<br/>Dashboard / Library / Chat / Research / Eval"] -->|REST HTTP| API["FastAPI Backend (:8000)"]
    API --> SVC["Application Services<br/>Ingestion / Chat / Research"]
    SVC --> RAG["AI / RAG Engine<br/>Extract · Token-Chunk · Embed · Hybrid RRF · Rerank · Safety · Citations"]
    SVC --> SQL["SQLite (WAL + FK)<br/>Optional PostgreSQL"]
    RAG --> QDRANT["Qdrant Vector DB<br/>Local Disk (dev) / Container (Docker)"]
    RAG --> OLLAMA["Native macOS Ollama<br/>qwen2.5:3b-instruct (Metal GPU)"]
```

Full architectural details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Backend API | Python 3.12, FastAPI, Pydantic v2, Uvicorn |
| Relational DB | SQLAlchemy 2.0 + SQLite (`WAL` + `PRAGMA foreign_keys=ON`; PostgreSQL optional) |
| Document Extraction | PyMuPDF, `python-docx`, Pillow, optional Tesseract OCR fallback |
| Embeddings & Reranking | PyTorch (ARM64 CPU/MPS, no CUDA), Transformers, Sentence Transformers (`BAAI/bge-small-en-v1.5`, optional `BAAI/bge-reranker-base`) |
| Retrieval | Dense Cosine (Qdrant), `BM25Plus` (`rank-bm25`), Hybrid RRF |
| Local LLM | Native macOS Ollama (`qwen2.5:3b-instruct`, configurable) |
| Frontend | Streamlit (enterprise light theme, pure REST client) |
| Testing | Pytest, HTTPX, mocked providers (`96 passed`) |
| Deployment | Docker, Docker Compose (Ollama remains native on macOS) |

---

## Native macOS Setup (Apple Silicon)

```bash
# 1. Install Python 3.12 (macOS system Python 3.9 is too old)
brew install python@3.12

# 2. Create & activate virtual environment
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 3. Copy environment template
cp .env.example .env

# 4. Ensure native Ollama is running with the default model
ollama pull qwen2.5:3b-instruct

# 5. Run the test suite
pytest

# 6. Start FastAPI backend (terminal 1)
uvicorn app.main:app --app-dir backend --reload

# 7. Start Streamlit frontend (terminal 2)
streamlit run frontend/app.py
```

- **UI:** `http://127.0.0.1:8501`
- **API Health:** `http://127.0.0.1:8000/health`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

---

## Docker Compose Deployment (Native macOS Ollama)

> **Important:** Docker Desktop/Colima is **not yet installed** on the development host, so Docker image builds and container startup are **authored and statically validated** (see `test_deployment_config.py`) but **not yet executed live**.

Once Docker Desktop (or Colima) is installed:
```bash
# Keep Ollama running natively on macOS so it uses Metal GPU acceleration:
ollama serve   # (or launch Ollama.app)

# Build and start Qdrant + FastAPI backend + Streamlit frontend:
docker compose up --build -d

# Check status and logs:
docker compose ps
docker compose logs -f backend

# Stop stack (preserves named volumes `qdrant_data`, `documind_data`, `hf_cache`):
docker compose down
```

Containers automatically configure `QDRANT_MODE=remote`, `QDRANT_URL=http://qdrant:6333`, `EMBEDDING_DEVICE=cpu`, and `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

---

## Verified Evaluation Snapshot (Dataset v1.0.0 — 30 Answerable + 6 Unanswerable)

| Experiment | Strategy | Doc Recall@5 | Passage Recall@5 | MRR | Avg Latency |
| --- | --- | ---: | ---: | ---: | ---: |
| **E1** | Dense `bge-small-en-v1.5` (`mps`) | `0.9889` | `0.9444` | `0.8094` | `11.11 ms` |
| **BM25** | `BM25Plus` lexical | `1.0000` | `0.9611` | `0.9000` | `0.62 ms` |
| **E3** | Hybrid Dense + BM25 RRF (`k=60`) | `0.9889` | `0.9333` | `0.9083` | `5.40 ms` |
| **E4** | Hybrid RRF + `bge-reranker-base` | `1.0000` | `0.9111` | `0.8722` | `244.74 ms` |
| **E5** | Tuned Hybrid RRF (`220/40, k=30`) | `0.9889` | `0.9333` | `0.8944` | `5.58 ms` |

- **Phase 7 end-to-end (`hybrid_rrf` + `qwen2.5:3b-instruct`):** Context Precision@5 `0.8972`, Reference Token F1 `0.4657`, Embedding Answer Relevancy `0.8497`, Heuristic Citation Faithfulness `0.8514`, Automated LLM-Judge Faithfulness `0.7793` (`29/30` valid JSON; same-family bias noted), Unanswerable abstention **`6/6`**, Invalid citations **`0`**, Mean E2E latency **`2,061.70 ms`** (`33.69` tok/s).
- **Safety safeguard:** Blocked `2/2` raw 3B prompt-injection hijacks in live evaluation (`0/3` benign false positives). Defense-in-depth only—not complete prompt-injection immunity.
- **Ragas:** Audited and skipped (`ragas 0.4.4` pulls 50+ LangChain/LangGraph/OpenAI deps and conflicts with `transformers 4.57.6`'s `huggingface_hub<1.0`).

---

## Documentation Index

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — 6-layer architecture, diagrams, and native Ollama + Docker topology.
- [RAG_PIPELINE.md](docs/RAG_PIPELINE.md) — Extraction, tokenizer-aware chunking, retrieval, citation sanitization, safety, and evaluation.
- [API_REFERENCE.md](docs/API_REFERENCE.md) — Complete REST endpoints, examples, and error schema.
- [DATABASE_SCHEMA.md](docs/DATABASE_SCHEMA.md) — Relational/vector split, tables, cascades, and SQLite migration.
- [DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md) — Environment audit, compatibility notes, and completed Phase 0–8 summary.
- [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — Real issues encountered, root causes, and verified fixes.

---

## Known Limitations

- **Docker runtime not installed on dev host:** Container images and Compose startup are ready and statically verified, not yet executed with a real Docker daemon.
- **Small evaluation corpus (3 docs, 19 chunks, 36 questions):** Strong for debugging; expand with full research papers for broader generalization benchmarks.
- **Prompt-injection defense:** Post-generation checks are defense-in-depth; subtle semantic attacks can still evade regex heuristics (hard boundary = zero arbitrary tool/code execution from document text).
- **Tesseract OCR & DOCX tables:** OCR binary not installed locally; DOCX tables not extracted yet.
- **Browser screenshots:** Not captured automatically because Chrome DevTools MCP is unavailable in this IDE environment; view live UI at `http://127.0.0.1:8501`.
