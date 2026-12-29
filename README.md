# DocuMind

**An AI-powered document research assistant built with Retrieval-Augmented Generation (RAG).**

DocuMind helps users search, understand, and compare information across PDF, DOCX, and TXT documents. It combines semantic search, keyword-based retrieval, and locally hosted language models to generate answers grounded in document content, with source-specific citations.

The project is built with Python, FastAPI, Streamlit, Qdrant, and Ollama. Its architecture separates document processing, retrieval, generation, and application logic, making the system easier to test, maintain, and extend.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Evaluation Results](#evaluation-results)
- [Security and Reliability](#security-and-reliability)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Docker Deployment](#docker-deployment)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Known Limitations](#known-limitations)
- [Documentation](#documentation)

---

## Overview

Working with multiple research papers and technical documents often involves repeatedly searching for information, comparing findings, and locating supporting passages.

DocuMind addresses this problem through a document-based RAG pipeline.

Users can upload documents, organize them into collections, ask questions across multiple sources, generate summaries, and compare research papers. Answers are generated using retrieved document passages rather than relying solely on the language model's internal knowledge.

The application also validates citation references and supports abstention when the available documents do not provide sufficient evidence.

**Design goals:**

- Keep answers grounded in retrieved document content.
- Preserve source information throughout document processing.
- Support multiple retrieval strategies.
- Keep the application modular and independently testable.
- Run language models locally through Ollama.
- Evaluate retrieval and generation using a reproducible dataset.

## Features

### Document Management

- Upload PDF, DOCX, and TXT files.
- Organize documents into collections.
- Extract text and document metadata.
- Detect duplicate documents using SHA-256 hashes.
- Track document processing states.
- Preview extracted content and source information.
- Retry failed processing jobs and manage uploaded documents.

### Document Retrieval

- Dense semantic retrieval using BGE embeddings.
- BM25Plus keyword-based retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Configurable retrieval depth.
- Optional cross-encoder reranking.
- Collection-level and multi-document search.

### Research Chat

- Ask questions about individual documents or collections.
- Maintain multi-turn conversations.
- Generate answers using retrieved passages.
- Display source-specific citations.
- Abstain when sufficient supporting evidence is unavailable.
- Handle potentially malicious instructions embedded in retrieved documents.

### Research Analysis

- Generate document summaries using hierarchical summarization.
- Compare multiple research papers.
- Extract information across selected documents.
- Identify missing information instead of inventing unsupported details.
- Display citations associated with research findings.

### Evaluation

- Versioned evaluation dataset.
- Retrieval benchmarking across different strategies.
- Answer quality and citation evaluation.
- Unanswerable-question testing.
- Latency measurements.
- Saved experiment results and reports.

---

## How It Works

DocuMind follows a Retrieval-Augmented Generation pipeline.

```mermaid
flowchart TD
    A["Upload Documents"] --> B["Document Extraction"]
    B --> C["Preprocessing"]
    C --> D["Tokenizer-Aware Chunking"]
    D --> E["Generate Embeddings"]
    E --> F["Store in Qdrant"]
    G["User Question"] --> H["Query Embedding"]
    H --> I["Dense Retrieval"]
    G --> J["BM25 Retrieval"]
    I --> K["Hybrid RRF Fusion"]
    J --> K
    K --> L["Optional Reranking"]
    L --> M["Context and Prompt Construction"]
    M --> N["Ollama Language Model"]
    N --> O["Citation and Safety Validation"]
    O --> P["Grounded Answer"]
```

### Processing Pipeline

1. **Extraction:** Text is extracted from PDF, DOCX, and TXT files.
2. **Preprocessing:** Extracted content is normalized while retaining relevant structural information.
3. **Chunking:** Documents are divided into overlapping, tokenizer-aware chunks.
4. **Embedding:** Each chunk is converted into a vector using the BGE embedding model.
5. **Indexing:** Vectors and their associated metadata are stored in Qdrant.
6. **Retrieval:** Dense and lexical retrieval identify relevant passages. Hybrid search combines rankings using RRF.
7. **Generation:** Retrieved passages are provided to the language model as supporting context.
8. **Validation:** Citation references and potentially unsafe generated responses are checked before the answer is returned.

### Chunking Configuration

The current embedding configuration uses:

| Parameter | Value |
|---|---:|
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Embedding dimensions | 384 |
| Maximum sequence length | 512 tokens |
| Chunk size | 380 tokens |
| Chunk overlap | 60 tokens |

Chunk boundaries are determined using the embedding model's tokenizer, rather than character counts.

### Citation Handling

Citations preserve the location information appropriate to each document format:

- **PDF:** Original page number.
- **DOCX:** Heading or section and paragraph index.
- **TXT:** Paragraph index or line range.

Citation validation checks references against retrieved source information. Unsupported or invalid citation labels are removed rather than presented as verified sources.

---

## Architecture

The application follows a layered architecture with separate responsibilities for presentation, API handling, application services, domain logic, infrastructure, and AI processing.

```mermaid
flowchart TB
    UI["Presentation Layer<br/>Streamlit"]
    API["API Layer<br/>FastAPI"]
    APP["Application Layer<br/>Services and Schemas"]
    DOMAIN["Domain Layer<br/>Entities and Interfaces"]
    INFRA["Infrastructure Layer<br/>SQLAlchemy, Qdrant, Storage"]
    AI["AI Engine<br/>Extraction, Retrieval, Generation, Evaluation"]

    UI --> API
    API --> APP
    APP --> DOMAIN
    APP --> INFRA
    APP --> AI
    AI --> INFRA
```

### Main Components

| Component | Responsibility |
|---|---|
| Streamlit | User interface and research workflows |
| FastAPI | REST endpoints and request handling |
| Application services | Document, chat, and research operations |
| Domain layer | Core entities and repository interfaces |
| SQLAlchemy | Relational persistence |
| Qdrant | Vector storage and similarity search |
| AI engine | Extraction, chunking, embeddings, retrieval, and generation |
| Ollama | Local language model inference |

The vector database is accessed through a repository abstraction, keeping retrieval logic independent of the underlying storage implementation.

Ollama runs natively on macOS during local development, allowing Apple Silicon acceleration where supported.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.12 |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Relational database | SQLAlchemy 2.x, SQLite |
| Vector database | Qdrant |
| Document extraction | PyMuPDF, python-docx |
| Embeddings | Sentence Transformers, Hugging Face Transformers |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Reranking | BAAI/bge-reranker-base (optional) |
| Lexical retrieval | BM25Plus |
| Local LLM | Ollama, qwen2.5:3b-instruct |
| Testing | Pytest, HTTPX |
| Deployment | Docker, Docker Compose |

The RAG pipeline is implemented directly in Python without relying on LangChain, LlamaIndex, or LangGraph.

---

## Evaluation Results

DocuMind includes a versioned evaluation dataset containing **36 manually reviewed questions**:

- 30 answerable questions.
- 6 unanswerable questions.

The dataset covers direct questions, semantic retrieval, multi-document questions, and multi-passage questions.

### Retrieval Benchmark

The following results were recorded during the retrieval experiments.

| Strategy | Document Recall@5 | Passage Recall@5 | MRR | Average Latency |
|---|---:|---:|---:|---:|
| Dense retrieval (E1) | 0.9889 | 0.9444 | 0.8094 | 11.11 ms |
| BM25Plus | 1.0000 | 0.9611 | 0.9000 | 0.62 ms |
| Hybrid RRF (E3) | 0.9889 | 0.9333 | 0.9083 | 5.40 ms |
| Hybrid + reranker (E4) | 1.0000 | 0.9111 | 0.8722 | 244.74 ms |
| Tuned hybrid (E5) | 0.9889 | 0.9333 | 0.8944 | 5.58 ms |

**Observations:**

- BM25Plus achieved the highest passage Recall@5 in these experiments.
- Hybrid RRF achieved the highest MRR.
- The cross-encoder reranker increased retrieval latency considerably and did not improve the measured retrieval results.
- Reranking is therefore disabled by default.

### End-to-End Evaluation

The Phase 7 evaluation recorded the following results:
| Metric | Result |
|---|---:|
| Context Precision@5 | 0.8972 |
| Reference Token F1 | 0.4657 |
| Embedding Answer Relevancy | 0.8497 |
| Heuristic Citation Faithfulness | 0.8514 |
| LLM-Judge Faithfulness | 0.7793 |
| LLM-Judge Answer Relevancy | 0.8569 |
| Answerable queries with supported status | 30/30 |
| Unanswerable queries correctly abstained | 6/6 |
| Invalid citation labels | 0 |
| Average end-to-end RAG latency | 2,061.70 ms |

The LLM judge returned valid JSON for 29 of 30 evaluated responses. The reported judge metrics exclude the parsing failure.

These results are experimental measurements, not guarantees of performance on arbitrary documents. Some metrics use automated or heuristic evaluation and should not be interpreted as proof that every generated factual statement is correct.

### Evaluation Artifacts

Saved results and reports are available in:

```text
evaluation/
├── datasets/
├── results/
└── reports/
```

The original E1 baseline and subsequent experiment artifacts are retained for comparison.

---

## Security and Reliability

Security checks are integrated into document ingestion and answer generation.

Current safeguards include:

- File extension, content signature, and size validation.
- SHA-256 duplicate detection.
- Safe server-generated upload filenames.
- Path traversal protection.
- Bounded file reading and controlled file storage.
- Database foreign-key enforcement.
- Standardized API errors without exposing internal stack traces.
- Separation of system instructions from retrieved document content.
- Post-generation citation validation.
- Detection and blocking of several tested prompt-injection patterns.
- No arbitrary shell, code, or tool execution from document content.

Prompt-injection safeguards are defense-in-depth measures. Pattern-based detection cannot guarantee protection against every possible attack.

---

## Project Structure

```text
DocuMind/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   ├── application/
│   │   │   ├── schemas/
│   │   │   └── services/
│   │   ├── core/
│   │   ├── domain/
│   │   │   ├── entities/
│   │   │   └── interfaces/
│   │   ├── infrastructure/
│   │   │   ├── database/
│   │   │   ├── external_services/
│   │   │   ├── storage/
│   │   │   └── vector_store/
│   │   ├── ai_engine/
│   │   │   ├── extraction/
│   │   │   ├── preprocessing/
│   │   │   ├── chunking/
│   │   │   ├── embeddings/
│   │   │   ├── retrieval/
│   │   │   ├── reranking/
│   │   │   ├── generation/
│   │   │   ├── prompts/
│   │   │   └── evaluation/
│   │   └── main.py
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
│   ├── uploads/
│   ├── processed/
│   └── sample_documents/
├── evaluation/
│   ├── datasets/
│   ├── results/
│   └── reports/
├── scripts/
├── docs/
├── Dockerfile
├── Dockerfile.frontend
├── docker-compose.yml
├── requirements.txt
├── requirements-backend.txt
├── requirements-frontend.txt
├── .env.example
└── README.md
```

---

## Getting Started

### Prerequisites

- macOS on Apple Silicon or another supported Python environment.
- Python 3.12.
- Git.
- Ollama.
- Docker Desktop and Docker Compose for container deployment.

### 1. Clone the Repository

```bash
git clone https://github.com/Deepakkumar-568/DocuMind.git
cd DocuMind
```

### 2. Create a Virtual Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Review `.env` and configure the model, database, storage paths, and other settings as needed.

Do not commit `.env` or other secret configuration files.

### 5. Start Ollama

Install Ollama if it is not already installed, then download the configured model:

```bash
ollama pull qwen2.5:3b-instruct
```

Make sure Ollama is running before starting the backend.

### 6. Start the Backend

From the project root:

```bash
uvicorn app.main:app --app-dir backend --reload
```

The API is available at:

```text
http://127.0.0.1:8000
```

Health check:

```text
http://127.0.0.1:8000/health
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Start the Frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/app.py
```

Open:

```text
http://127.0.0.1:8501
```

---

## Docker Deployment

Docker Compose is configured to run the following services:

| Service | Container Port | Default Host Port |
|---|---:|---:|
| Qdrant | 6333 | 6333 |
| FastAPI | 8000 | 8001 |
| Streamlit | 8501 | 8502 |

The alternate backend and frontend host ports allow the containerized application to run alongside the native development servers.

### Ollama Configuration

Ollama remains native to macOS so that local inference can use Apple Silicon acceleration.

The backend container connects to it through:

```text
http://host.docker.internal:11434
```

### Build and Start

Make sure Docker Desktop is running and Ollama is available on the host.

```bash
docker compose config --quiet
docker compose up --build -d
```

Check container status:

```bash
docker compose ps
```

Inspect logs:

```bash
docker compose logs -f backend
```

### Docker URLs

```text
Frontend:       http://127.0.0.1:8502
Backend:        http://127.0.0.1:8001
API Docs:       http://127.0.0.1:8001/docs
Health Check:   http://127.0.0.1:8001/health
Qdrant:         http://127.0.0.1:6333
```

### Persistent Storage

Docker Compose uses separate named volumes for:

- Application data.
- Qdrant storage.
- Hugging Face model cache.

These volumes are separate from the native `data/` directory. The containerized application therefore starts with its own storage rather than automatically reusing the native development database.

### Stop the Deployment

```bash
docker compose down
```

This stops and removes the containers and network while preserving named volumes.

Use `docker compose down -v` only when you intentionally want to delete the Docker volumes and their stored data.

**Deployment status:** Verified live on Apple Silicon macOS (Docker Desktop `29.10.2`, Compose `v5.8.1`, `linux/arm64`). The backend installs CPU-only PyTorch (`torch-2.16.0+cpu`, avoiding multi-GB CUDA wheels). All three containers start healthy (`qdrant:6333`, `backend:8001`, `frontend:8502`), communicate with remote Qdrant and native macOS Ollama (`host.docker.internal:11434`), pass `13/13` live E2E checks (upload, CPU embeddings, dense/BM25/hybrid retrieval, grounded chat, abstention, streamed summarization, comparison, and `docker compose restart` persistence), and were verified across all 5 pages in Chrome via Chrome DevTools MCP (`0` JS errors).

---

## Testing

The project uses Pytest and HTTPX for unit and API-level testing.

Run the complete test suite:

```bash
pytest -q
```

The latest QA run completed with:

```text
105 passed
0 failed
0 skipped
6 warnings
```

The QA process also included API, database, document upload, citation, safety, and application-page checks.

Native application smoke tests, full Docker runtime E2E verification (`13/13` passed, including restart persistence), and live Chrome DevTools MCP checks across all five pages passed.

---

## Known Limitations

- The evaluation dataset is relatively small and currently contains three evaluation documents and 36 questions.
- Long-document summaries may use representative chunk sampling in fast mode; this can omit details present in unselected passages.
- The local 3B language model may occasionally produce invalid citation labels or incomplete responses.
- Prompt-injection detection uses deterministic checks and cannot guarantee detection of novel or multilingual attacks.
- OCR requires an external Tesseract installation and is not enabled by default.
- DOCX table extraction is not yet implemented.
- Ragas was evaluated but not integrated because of dependency compatibility issues; custom evaluation metrics are used instead.
- `qdrant-client 1.21.0` vs `qdrant/qdrant:v1.13.4` exceeds Qdrant's official `±1` minor-version compatibility window (logs a startup warning; current upsert/search/persistence checks pass). Upgrade to `qdrant/qdrant:v1.21.0` on a fresh Docker volume rather than jumping a populated volume across 8 minor versions.

---

## Documentation

Additional technical documentation is available in the `docs/` directory.

| Document | Description |
|---|---|
| `ARCHITECTURE.md` | System architecture and component responsibilities |
| `RAG_PIPELINE.md` | Extraction, chunking, retrieval, and generation |
| `API_REFERENCE.md` | REST endpoints and response formats |
| `DATABASE_SCHEMA.md` | Database entities and relationships |
| `DEVELOPMENT_GUIDE.md` | Development environment and implementation notes |
| `TROUBLESHOOTING.md` | Known issues and fixes |
| `QA_AUDIT_REPORT.md` | Latest quality assurance findings |
| `QA_TEST_CASES.md` | Test coverage and test scenarios |
| `BUG_FIX_LOG.md` | Recorded bug fixes |
| `DEPLOYMENT_READINESS.md` | Deployment checks and outstanding work |

---

<<<<<<< HEAD
=======
## Project Status

The core document ingestion, retrieval, generation, research analysis, evaluation, and native macOS application workflows have been implemented and tested.

The project is complete for local macOS native and Docker Compose deployment (with native Ollama), verified across automated tests, live E2E checks, persistence tests, and Chrome DevTools MCP browser inspection. See [DEPLOYMENT_READINESS.md](docs/DEPLOYMENT_READINESS.md) for details and future production-hardening gaps.
>>>>>>> d8e3f4b (chore: verify Docker deployment, use CPU PyTorch, and polish Streamlit nav)

**Repository:** [DocuMind on GitHub](https://github.com/Deepakkumar-568/DocuMind)

