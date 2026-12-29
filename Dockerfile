# DocuMind Backend Dockerfile (FastAPI + PyMuPDF + Sentence Transformers + Qdrant Client)
# NOTE: Docker on Apple Silicon runs inside a Linux VM without macOS Metal/MPS access.
#       Always set EMBEDDING_DEVICE=cpu inside containers and run Ollama natively on macOS
#       reachable via OLLAMA_BASE_URL=http://host.docker.internal:11434.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    EMBEDDING_DEVICE=cpu

WORKDIR /app

# Optional system runtime dependencies (libgomp1 for PyTorch/OpenMP CPU threads).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user before installing app files.
RUN groupadd --system documind && useradd --system --gid documind --create-home documind

COPY requirements.txt /app/requirements.txt
# Exclude Streamlit/frontend-only packages inside the backend image via requirements-backend.txt.
COPY requirements-backend.txt /app/requirements-backend.txt
# Install CPU-only PyTorch first so Linux/ARM64 builds do not pull multi-GB NVIDIA CUDA wheels.
RUN pip install --no-cache-dir --default-timeout=300 --retries=10 \
    --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0,<3.0.0" \
    && pip install --no-cache-dir --default-timeout=300 --retries=10 \
    -r /app/requirements-backend.txt

COPY backend/app /app/backend/app

RUN mkdir -p /app/data/uploads /app/data/processed /app/data/qdrant /app/.cache/huggingface \
    && chown -R documind:documind /app

USER documind

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000"]
