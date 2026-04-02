#!/bin/bash
set -e

echo "🚀 RAG Service starting..."

# ── Pre-flight checks ─────────────────────────────────────────────────────────

# Ensure required env var is set
if [ -z "$GROQ_API_KEYS" ]; then
    echo "❌ ERROR: GROQ_API_KEYS environment variable is not set."
    echo "   Set it in your .env file or as a Docker environment variable."
    exit 1
fi

# Ensure data directories exist
mkdir -p /app/data/uploads /app/data/chroma_db

echo "✅ Environment validated"
echo "   GROQ_MODEL     = ${GROQ_MODEL:-llama-3.3-70b-versatile}"
echo "   WORKERS       = ${WORKERS:-4}"
echo "   PORT          = ${PORT:-8000}"
echo "   AUTH_ENABLED  = ${API_KEY_ENABLED:-false}"

# ── Start Uvicorn ──────────────────────────────────────────────────────────────
# --proxy-headers and --forwarded-allow-ips are required because Nginx sits
# in front and forwards requests (otherwise app sees Nginx's IP, not real client IP)

exec uvicorn main:app \
    --host 0.0.0.0 \
    --port "${PORT:-8000}" \
    --workers "${WORKERS:-4}" \
    --log-level "${LOG_LEVEL:-info}" \
    --access-log \
    --proxy-headers \
    --forwarded-allow-ips "*"
