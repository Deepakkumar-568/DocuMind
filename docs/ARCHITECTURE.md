# DocuMind Architecture

> **Phase:** Phase 8 — Final Implemented Architecture (6 clean layers, zero heavy RAG frameworks)

DocuMind follows a **clean, layered, modular architecture** that separates UI, HTTP transport, business orchestration, domain rules, external infrastructure, and the AI/RAG engine. This keeps every expensive or replaceable component—embedding models, vector database, relational database, and LLM provider—swappable without rewriting business logic.

---

## 1. Architectural Layers

```mermaid
flowchart TB
    subgraph Presentation["1. Presentation Layer (Streamlit)"]
        UI["Dashboard / Library / Chat / Research / Evaluation"]
    end

    subgraph API["2. API Layer (FastAPI)"]
        Routes["REST Routes & Request Validation (Pydantic)"]
        DI["Dependency Injection (dependencies.py)"]
    end

    subgraph Application["3. Application / Service Layer"]
        DocSvc["Document & Collection Services"]
        IngSvc["Ingestion Orchestrator"]
        ChatSvc["Chat Orchestrator"]
        ResSvc["Summarization & Comparison Services"]
        EvalSvc["Evaluation Orchestrator"]
    end

    subgraph Domain["4. Domain Layer (Pure Python)"]
        Entities["Entities: Document, Collection, Chunk, Conversation, Message"]
        Interfaces["Interfaces (Protocols/ABCs): VectorStore, EmbeddingProvider, LLMProvider, Repositories"]
        Rules["Domain Rules & Exceptions"]
    end

    subgraph AIEngine["5. AI / RAG Engine"]
        Extract["Extraction (PDF, DOCX, TXT, OCR)"]
        Preproc["Preprocessing"]
        Chunk["Tokenizer-Aware Chunking"]
        Embed["Embeddings"]
        Retrieve["Dense + BM25 + Hybrid Retrieval"]
        Rerank["Cross-Encoder Reranking"]
        Prompts["Prompt Builder & Injection Defense"]
        Gen["Generation & Citation Mapper"]
        Eval["Custom Metrics & Ragas Integration"]
    end

    subgraph Infra["6. Infrastructure Layer"]
        SQL["SQLite / PostgreSQL (SQLAlchemy)"]
        FS["Local File Storage"]
        Qdrant["Qdrant Vector Database"]
        Ollama["Native macOS Ollama API"]
        HF["Hugging Face / Sentence Transformers"]
    end

    UI -->|HTTP/JSON| Routes
    Routes --> DI
    DI --> Application
    Application --> Domain
    Application --> AIEngine
    Infra -.->|implements| Interfaces
    AIEngine --> Interfaces
    Application --> Interfaces
```

### Layer Responsibilities

| Layer | Responsibility | Must NOT Contain |
| --- | --- | --- |
| **Presentation (`frontend/`)** | Render pages, forms, document library, chat UI, clickable citations, and evaluation charts via REST calls to FastAPI. | RAG logic, direct DB access, PyMuPDF/Qdrant/Ollama imports. |
| **API (`backend/app/api/`)** | Route definitions, Pydantic request/response validation, HTTP status codes, dependency wiring, structured error responses. | Chunking algorithms, SQL queries, prompt templates. |
| **Application (`backend/app/application/`)** | Use-case orchestration (upload -> extract -> chunk -> embed -> index; question -> retrieve -> rerank -> prompt -> generate -> persist). | FastAPI `Request`/`Response` objects or direct SDK coupling. |
| **Domain (`backend/app/domain/`)** | Core entities, value objects, repository/provider interfaces (`Protocol`/`ABC`), processing states, and business rules. | Third-party imports (`fastapi`, `sqlalchemy`, `qdrant_client`, `torch`, `ollama`). |
| **AI / RAG Engine (`backend/app/ai_engine/`)** | Pure, testable NLP & RAG modules: extraction, preprocessing, tokenizer-aware chunking, embedding wrapper, retrieval, reranking, prompting, citation mapping, and evaluation metrics. | HTTP handlers or relational ORM models. |
| **Infrastructure (`backend/app/infrastructure/`)** | Concrete adapters for SQLAlchemy (SQLite/PostgreSQL), local filesystem, Qdrant, Ollama HTTP client, and Hugging Face model loading. | Business workflows or prompt-building rules. |

---

## 2. Dependency Rules & SOLID Principles

- **Dependency Inversion:** High-level services (`ChatService`, `IngestionService`) depend on domain interfaces (`VectorStoreRepository`, `EmbeddingProvider`, `LLMProvider`, `DocumentRepository`), not concrete implementations. This enables:
  - Swapping `Ollama` for another LLM without editing chat orchestration.
  - Swapping `BAAI/bge-small-en-v1.5` for another embedding model without editing chunking or retrieval orchestration.
  - Substituting lightweight fakes/mocks during Pytest runs with zero model downloads.
- **Single Responsibility:** Extractors only extract; chunkers only split with token budgets; embedders only compute normalized vectors; retrievers only rank passages.
- **No Circular Dependencies:** Dependencies point inward toward `domain/` (API → Application → Domain ← Infrastructure; Application → AI Engine).
- **No Premature Frameworks:** No LangChain, LlamaIndex, or LangGraph—every step in the RAG pipeline stays transparent, debuggable, and interview-explainable.

---

## 3. Document-to-Answer Data Flow

### A. Ingestion Pipeline (Write Path)

```mermaid
flowchart LR
    Upload["User uploads PDF / DOCX / TXT"] --> Validate["Validate extension, magic bytes, size, SHA-256 duplicate check"]
    Validate --> Save["Store safe filename in data/uploads/ & DB row (PENDING)"]
    Save --> StatusProc["Update status: PROCESSING"]
    StatusProc --> Extract["Extract structured units (page / paragraph / line / heading)"]
    Extract --> Preprocess["Normalize whitespace, clean artifacts, preserve metadata"]
    Preprocess --> Chunk["Tokenizer-aware chunking (350–400 tokens, 50–75 overlap, <=512 hard cap)"]
    Chunk --> Embed["Batch embed with BAAI/bge-small-en-v1.5 + L2 normalize"]
    Embed --> StoreVec["Upsert vectors + metadata to Qdrant"]
    Embed --> StoreMeta["Save chunk metadata rows to SQLite/PostgreSQL"]
    StoreVec --> Done["Update status: COMPLETED (or FAILED with error reason)"]
    StoreMeta --> Done
```

**Deletion & Consistency:** Deleting a document removes its vectors from Qdrant, its chunk rows and document row from the relational DB inside a safe cleanup flow, and its stored file from disk—preventing orphaned chunks or ghost citations.

### B. Query & Answer Pipeline (Read Path)

```mermaid
flowchart LR
    Q["User question + optional collection/doc filters + chat history"] --> QEmbed["Embed query (same model & normalization as docs)"]
    QEmbed --> Dense["Dense vector search (Qdrant)"]
    Q --> BM25["BM25 keyword search (Phase 6)"]
    Dense --> Merge["Merge, deduplicate & score fuse (Hybrid RRF in Phase 6)"]
    BM25 --> Merge
    Merge --> Rerank["Optional cross-encoder rerank (bge-reranker-base, Phase 6)"]
    Rerank --> Gate{"Sufficient relevant context?"}
    Gate -->|No| Abstain["Return grounded 'insufficient information' response"]
    Gate -->|Yes| Prompt["Wrap passages in untrusted-context delimiters + system rules"]
    Prompt --> LLM["Ollama local inference (Qwen2.5 3B Instruct)"]
    LLM --> Cite["Validate & map citations to retrieved chunk metadata"]
    Cite --> Persist["Store message & citations in SQLite/PostgreSQL"]
    Persist --> Resp["Structured response: answer, citations, retrieved_chunks, evidence_status, model_name"]
```

---

## 4. Native macOS Ollama + Docker Topology

On Apple Silicon (MacBook Air M5), Docker containers run inside a Linux VM and **cannot directly access macOS Metal GPU acceleration**. Therefore, **Ollama always runs natively on macOS**.

```mermaid
flowchart LR
    subgraph Host["macOS Host (Apple M5 - Metal GPU)"]
        OllamaNative["Ollama Service (Native)<br/>localhost:11434"]
        subgraph LocalMode["Option A: Native Local Dev (Phases 1–7)"]
            FE_L["Streamlit UI"]
            BE_L["FastAPI Backend"]
            Qdrant_L["Qdrant (Docker or Local Disk Mode)"]
        end
        subgraph DockerMode["Option B: Docker Compose (Phase 8)"]
            FE_D["Streamlit Container"]
            BE_D["FastAPI Container"]
            Qdrant_D["Qdrant Container"]
        end
    end

    FE_L --> BE_L
    BE_L --> Qdrant_L
    BE_L -->|"OLLAMA_BASE_URL=http://localhost:11434"| OllamaNative

    FE_D --> BE_D
    BE_D --> Qdrant_D
    BE_D -->|"OLLAMA_BASE_URL=http://host.docker.internal:11434"| OllamaNative
```

| Execution Mode | `OLLAMA_BASE_URL` | `QDRANT_URL` / Storage |
| --- | --- | --- |
| Native macOS local dev | `http://localhost:11434` | `http://localhost:6333` (Docker) or local path fallback (`QDRANT_MODE=local`) |
| Dockerized backend | `http://host.docker.internal:11434` | `http://qdrant:6333` |

No hostnames are hardcoded in business logic; all service URLs, timeouts, and model names live in `core/config.py` backed by environment variables.
