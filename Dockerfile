# ── Stage 1: Builder ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ git curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies into an isolated prefix
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install only runtime system deps (PyMuPDF needs libglib2.0-0)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1-mesa-glx curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY . .

# Create data directories (overridden by volume mounts in production)
RUN mkdir -p data/uploads data/chroma_db && \
    chmod -R 755 data/

# Make scripts executable
RUN chmod +x scripts/entrypoint.sh scripts/healthcheck.sh

# Create non-root user for security
RUN groupadd -r raguser && useradd -r -g raguser raguser && \
    chown -R raguser:raguser /app

USER raguser

# Expose the port Uvicorn will listen on
EXPOSE 8000

# Health check — calls the /health endpoint every 30s
# start-period=60s allows sentence-transformers model to download on first boot
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD /app/scripts/healthcheck.sh

# Entrypoint handles pre-flight checks then starts Uvicorn
ENTRYPOINT ["/app/scripts/entrypoint.sh"]
