# DocuMind

### AI-Powered Document Research Assistant

DocuMind is a document research application that helps users find, understand, and compare information across PDF, DOCX, and TXT files.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant passages from uploaded documents and provide answers with source-specific citations. Instead of relying entirely on a language model's pre-trained knowledge, DocuMind uses the user's documents as the primary source of information.

The application supports document management, semantic and keyword search, conversational research, document summarization, paper comparison, and retrieval evaluation.

**Built with Python, FastAPI, Streamlit, Qdrant, and Ollama.**

---

## Key Features

### 1. Document Management
- Upload PDF, DOCX, and TXT documents.
- Organize documents into collections.
- Extract and process document content.
- Detect duplicate files using SHA-256 hashing.
- Track document processing status.
- Preview documents and extracted information.
- Safely delete documents and collections.

### 2. Intelligent Document Retrieval
- Dense semantic search using BGE embeddings.
- Keyword-based retrieval using BM25Plus.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Optional cross-encoder reranking.
- Search across multiple documents and collections.

### 3. AI Research Chat
- Ask questions about uploaded documents.
- Maintain multi-turn conversations.
- Generate answers using retrieved document passages.
- Display source-specific citations.
- Avoid generating unsupported answers when evidence is insufficient.
- Include safeguards against prompt injection in retrieved content.

### 4. Research Analysis
- Generate document summaries.
- Support hierarchical summarization for longer documents.
- Compare multiple research papers.
- Extract relevant information across documents.
- Provide supporting citations for research findings.

### 5. Evaluation Center
- Benchmark different retrieval strategies.
- Measure Document Recall@5 and Passage Recall@5.
- Evaluate answer relevance and citation faithfulness.
- Test unanswerable questions.
- Measure retrieval and generation latency.
- Store experiment results for comparison.

---

## How DocuMind Works

DocuMind follows a Retrieval-Augmented Generation pipeline.

```mermaid
flowchart TD
    A[Upload Documents] --> B[Text Extraction]
    B --> C[Preprocessing]
    C --> D[Tokenizer-Aware Chunking]
    D --> E[BGE Embeddings]
    E --> F[Qdrant Vector Database]

    G[User Question] --> H[Query Processing]
    H --> I[Dense Retrieval]
    H --> J[BM25 Retrieval]
    I --> K[Hybrid RRF Fusion]
    J --> K
    K --> L[Optional Reranking]
    L --> M[Context Construction]
    M --> N[Ollama LLM]
    N --> O[Citation and Safety Validation]
    O --> P[Grounded Response]
```

### Processing Pipeline

1. **Document extraction:** Extract text from supported file formats.
2. **Preprocessing:** Normalize extracted text while retaining document structure.
3. **Chunking:** Divide documents into overlapping, tokenizer-aware chunks.
4. **Embedding:** Convert document chunks into vector representations.
5. **Indexing:** Store vectors and metadata in Qdrant.
6. **Retrieval:** Retrieve relevant passages using dense and lexical search.
7. **Hybrid ranking:** Combine retrieval results using Reciprocal Rank Fusion.
8. **Generation:** Pass relevant context to the locally hosted language model.
9. **Validation:** Validate citations and apply safety checks before returning the response.

### Chunking Configuration

| Parameter | Configuration |
|---|---|
| Embedding model | BAAI/bge-small-en-v1.5 |
| Embedding dimensions | 384 |
| Chunk size | 380 tokens |
| Chunk overlap | 60 tokens |
| Maximum sequence length | 512 tokens |

---

## System Architecture

The application uses a layered architecture that separates the user interface, API, application services, domain logic, infrastructure, and AI processing.

| Layer | Responsibility |
|---|---|
| Presentation | Streamlit interface |
| API | FastAPI endpoints |
| Application | Document, chat, and research services |
| Domain | Business entities and interfaces |
| Infrastructure | Database, storage, and vector database |
| AI Engine | Extraction, embeddings, retrieval, generation, and evaluation |

The RAG pipeline is implemented directly in Python without LangChain, LlamaIndex, or LangGraph.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming language | Python 3.12 |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Relational database | SQLite, SQLAlchemy |
| Vector database | Qdrant |
| Language model runtime | Ollama |
| Language model | Qwen 2.5 3B Instruct |
| Embeddings | Sentence Transformers |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Lexical search | BM25Plus |
| Hybrid retrieval | Reciprocal Rank Fusion |
| Optional reranking | BAAI/bge-reranker-base |
| PDF processing | PyMuPDF |
| Word document processing | python-docx |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Orchestration | Docker Compose |
| Version control | Git and GitHub |

---

## Evaluation Results

DocuMind includes a versioned evaluation dataset containing 36 questions:

- 30 answerable questions.
- 6 unanswerable questions.

### Retrieval Benchmark

| Retrieval Strategy | Document Recall@5 | Passage Recall@5 | MRR |
|---|---:|---:|---:|
| Dense Retrieval | 0.9889 | 0.9444 | 0.8094 |
| BM25Plus | 1.0000 | 0.9611 | 0.9000 |
| Hybrid RRF | 0.9889 | 0.9333 | 0.9083 |
| Hybrid + Reranker | 1.0000 | 0.9111 | 0.8722 |
| Tuned Hybrid | 0.9889 | 0.9333 | 0.8944 |

### End-to-End RAG Evaluation

| Metric | Result |
|---|---:|
| Context Precision@5 | 0.8972 |
| Reference Token F1 | 0.4657 |
| Embedding Answer Relevancy | 0.8497 |
| Citation Faithfulness | 0.8514 |
| LLM-Judge Faithfulness | 0.7793 |
| Unanswerable Questions Correctly Rejected | 6/6 |
| Invalid Citation Labels | 0 |
| Average End-to-End Latency | 2.06 seconds |

These results come from the project's evaluation dataset and should be treated as experimental measurements rather than guarantees for every document or query.

Evaluation artifacts are available under `evaluation/`.

---

## Security and Reliability

The application includes several safeguards:

- File type and content validation.
- Upload size restrictions.
- SHA-256 duplicate detection.
- Path traversal protection.
- Bounded file reading.
- Database foreign-key enforcement.
- Citation validation.
- Prompt-injection detection.
- Controlled handling of API errors.
- Separation of system instructions and retrieved document content.

Prompt-injection detection is a defense-in-depth measure and does not guarantee detection of every possible attack.

---

## Project Structure

```text
DocuMind/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── application/
│   │   ├── core/
│   │   ├── domain/
│   │   ├── infrastructure/
│   │   └── ai_engine/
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
├── docs/
├── scripts/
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

Follow these steps to run DocuMind locally.

### Prerequisites

Install the following:

- Python 3.12
- Git
- Ollama
- Docker Desktop (optional, for containerized deployment)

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

Review the environment configuration and adjust values if necessary.

Do not commit your `.env` file or private configuration values.

### 5. Install and Start Ollama

Install Ollama from its official website:

https://ollama.com/

Download the configured language model:

```bash
ollama pull qwen2.5:3b-instruct
```

Ensure Ollama is running before starting the backend.

### 6. Start the Backend

From the project root:

```bash
uvicorn app.main:app --app-dir backend --reload
```

Backend endpoints:

| Service | URL |
|---|---|
| API | http://127.0.0.1:8000 |
| Health Check | http://127.0.0.1:8000/health |
| Swagger Documentation | http://127.0.0.1:8000/docs |

### 7. Start the Frontend

Open a second terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/app.py
```

Open the application:

http://127.0.0.1:8501

---

## Docker Deployment

DocuMind also supports deployment using Docker Compose.

The deployment consists of three containers:

| Service | Container Port | Host Port |
|---|---:|---:|
| Qdrant | 6333 | 6333 |
| FastAPI | 8000 | 8001 |
| Streamlit | 8501 | 8502 |

### Start Ollama

Ollama runs natively on the host machine. This allows local inference to use Apple Silicon acceleration where supported.

The backend container connects to Ollama through:

```text
http://host.docker.internal:11434
```

### Build and Start Containers

Make sure Docker Desktop and Ollama are running.

```bash
docker compose config --quiet
docker compose up --build -d
```

Check container status:

```bash
docker compose ps
```

View backend logs:

```bash
docker compose logs -f backend
```

### Application URLs

| Service | URL |
|---|---|
| Frontend | http://127.0.0.1:8502 |
| Backend API | http://127.0.0.1:8001 |
| Swagger Docs | http://127.0.0.1:8001/docs |
| Health Check | http://127.0.0.1:8001/health |
| Qdrant | http://127.0.0.1:6333 |

### Persistent Storage

Docker Compose uses separate named volumes for:

- Application data.
- Qdrant vector storage.
- Hugging Face model cache.

These volumes are independent of the native `data/` directory.

To stop the deployment:

```bash
docker compose down
```

This preserves named volumes.

**Important:** `docker compose down -v` deletes the named volumes and their stored data. Only use it when you intentionally want to reset the Docker deployment.

---

## Testing

DocuMind uses Pytest and HTTPX for automated testing.

Run the complete test suite:

```bash
pytest -q
```

Latest recorded automated test results:

```text
105 passed
0 failed
0 skipped
6 warnings
```

Additional verification included:

- Backend API and database testing.
- Document upload and validation testing.
- Retrieval and citation testing.
- Prompt-injection safety checks.
- Streamlit application page testing.
- Docker deployment and restart persistence.
- Chrome browser testing across all five application pages.

The Docker deployment passed 13/13 live end-to-end checks in the recorded QA run.

---

## Known Limitations

- The evaluation dataset is relatively small and should be expanded for broader benchmarking.
- Long-document summarization may use representative chunk sampling in fast mode.
- The local 3B model may occasionally generate incomplete responses or imperfect citations.
- Prompt-injection detection cannot guarantee protection against every possible attack.
- OCR requires an external Tesseract installation.
- DOCX table extraction is not currently implemented.
- Ragas is not integrated; custom evaluation metrics are used.
- The current Qdrant client and server versions have a documented minor-version compatibility warning. See `docs/DEPLOYMENT_READINESS.md` before upgrading an existing populated Qdrant volume.

---

## Technical Documentation

Further implementation and testing details are available in the `docs/` directory.

| Document | Description |
|---|---|
| `ARCHITECTURE.md` | System architecture |
| `RAG_PIPELINE.md` | Document processing and RAG implementation |
| `API_REFERENCE.md` | Backend API endpoints |
| `DATABASE_SCHEMA.md` | Database design |
| `DEVELOPMENT_GUIDE.md` | Development instructions |
| `TROUBLESHOOTING.md` | Common issues and solutions |
| `QA_AUDIT_REPORT.md` | QA findings |
| `QA_TEST_CASES.md` | Test scenarios |
| `BUG_FIX_LOG.md` | Bug fixes |
| `DEPLOYMENT_READINESS.md` | Deployment verification |

---

## Project Repository

**GitHub:** https://github.com/Deepakkumar-568/DocuMind

DocuMind is an ongoing engineering project focused on building a practical, locally operated document research system with transparent retrieval, source attribution, and reproducible evaluation.