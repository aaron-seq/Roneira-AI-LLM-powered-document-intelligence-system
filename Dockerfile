# Container image for the Document Intelligence API. The production and
# development stages run the same application.

# ---------------------------------------------------------------- builder
FROM python:3.11-slim AS builder

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Build toolchain is needed for wheels without a manylinux build; it stays in
# this stage and never reaches the runtime image.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# The CPU build of PyTorch. The default Linux package adds about 5 GB of NVIDIA
# libraries. For a GPU, pass the index of a CUDA build as a build argument.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install torch --index-url "$TORCH_INDEX_URL" \
    && /opt/venv/bin/pip install -r requirements.txt

# ---------------------------------------------------------------- models
# With --build-arg BAKE_MODELS=true the model weights (about 180 MB) go into the
# image, and a container needs no download and no network to become ready. Off by
# default, because the build then needs huggingface.co. Without it, or for any
# other model, the service downloads what it needs when it starts.
#
# A stage of its own, so a change to the application does not download them again.
FROM builder AS models

ARG BAKE_MODELS=false
ARG EMBEDDING_MODEL=all-MiniLM-L6-v2
ARG RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
ENV HF_HOME=/opt/models
RUN mkdir -p "$HF_HOME" \
    && if [ "$BAKE_MODELS" = "true" ]; then \
        /opt/venv/bin/python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('$EMBEDDING_MODEL'); CrossEncoder('$RERANK_MODEL')"; \
    fi

# ------------------------------------------------------------------- base
# Shared runtime layer: interpreter, OS packages, user, directories.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    HF_HOME=/opt/models \
    PATH="/opt/venv/bin:$PATH"

# curl for the healthcheck; libmagic for content-type sniffing on upload;
# tesseract for OCR — it is a system package, so without it scanned documents
# would be refused inside the container while working on the host.
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl libmagic1 tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN useradd --create-home --shell /bin/bash --uid 1000 app

COPY --from=builder /opt/venv /opt/venv
COPY --from=models --chown=app:app /opt/models /opt/models

WORKDIR /app

# Writable paths for uploads, the SQLite database and, so that it can be removed,
# the search index of older versions.
RUN mkdir -p /app/data /app/uploads /app/processed /app/chroma_db /app/logs \
    && chown -R app:app /app /opt/venv

# ------------------------------------------------------------- production
FROM base AS production

COPY --chown=app:app backend/ ./backend/
COPY --chown=app:app gunicorn.conf.py ./
# Migrations are applied at startup (DB_AUTO_MIGRATE, default on), so the
# revision scripts have to be in the image.
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app migrations/ ./migrations/

USER app

EXPOSE 8000

# Liveness must not depend on the database: a transient DB outage should not
# make the orchestrator kill an otherwise healthy container. It does not
# depend on the embedding model either, which loads in the background. Gate
# *traffic* on /api/health/ready, which does wait for the model.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health/live || exit 1

# Uvicorn workers under Gunicorn: Gunicorn supervises and recycles processes,
# uvicorn provides the ASGI event loop.
CMD ["gunicorn", "backend.main:app", "--config", "gunicorn.conf.py"]

# ------------------------------------------------------------ development
FROM base AS development

# Source is bind-mounted by docker-compose, so nothing is copied here.
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health/live || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
