# =============================================================================
# Backend Dockerfile — python:3.11-slim-bookworm, CPU-only
# Build context: backend/
# =============================================================================
FROM python:3.11-slim-bookworm

# ── System dependencies ───────────────────────────────────────────────────────
# libgl1          : OpenCV / RapidOCR image I/O
# libglib2.0-0    : GLib (Pillow, PyMuPDF transitive dep)
# libgomp1        : OpenMP used by onnxruntime CPU kernels
# curl            : healthcheck probe
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Non-root user ─────────────────────────────────────────────────────────────
RUN groupadd -r app && useradd -r -g app -d /app -s /sbin/nologin app

WORKDIR /app

# ── Python dependencies (layer-cached until requirements change) ──────────────
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────────────────────
# Application package and its small production classifier artifact
COPY app/ ./app/

# ── Writable runtime directories ──────────────────────────────────────────────
RUN mkdir -p /app/uploads /app/model_cache/fastembed && \
    chown -R app:app /app/uploads /app/model_cache

# ── Environment ───────────────────────────────────────────────────────────────
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/app/model_cache/fastembed \
    UPLOAD_DIR=/app/uploads

USER app

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -fs http://127.0.0.1:8000/api/health || exit 1

# 1 worker: single process for the configured backend memory budget
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-keep-alive", "75"]
