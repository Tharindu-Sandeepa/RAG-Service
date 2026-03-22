import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import DATA_DIR, UPLOADS_DIR, CHROMA_DIR
from storage.database import init_db
from middleware.auth import APIKeyMiddleware
from routers.rag import router as rag_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    logger.info("Starting RAG Service...")

    # Initialize database tables
    init_db()
    logger.info("Database initialized")

    # Pre-load embedding model (so first request isn't slow)
    from services.ingestion import get_embed_model
    get_embed_model()
    logger.info("Embedding model loaded")

    # Pre-initialize ChromaDB client
    from services.ingestion import get_chroma_client
    get_chroma_client()
    logger.info("ChromaDB client initialized")

    logger.info("RAG Service ready")
    yield
    logger.info("RAG Service shutting down")


app = FastAPI(
    title="RAG Service API",
    description="Self-hosted RAG service with DeepSeek LLM",
    version="1.0.0",
    lifespan=lifespan,
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Auth middleware ──────────────────────────────────────────────────────────
app.add_middleware(APIKeyMiddleware)


# ─── Exception Handlers ──────────────────────────────────────────────────────


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Override FastAPI's default validation error format."""
    errors = exc.errors()
    msg = errors[0]["msg"] if errors else "Validation error"
    return JSONResponse(
        status_code=422,
        content={"error": msg, "success": False},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler — always return JSON."""
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "success": False},
    )


# ─── Routes ───────────────────────────────────────────────────────────────────
app.include_router(rag_router, prefix="/v0")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "rag-service"}
