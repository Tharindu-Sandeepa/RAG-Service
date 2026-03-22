import os
from dotenv import load_dotenv

load_dotenv()

# ─── LLM ─────────────────────────────────────────────────────────────────────
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-chat")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.deepseek.com/v1")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# ─── EMBEDDING ───────────────────────────────────────────────────────────────
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")
SQLITE_PATH = os.path.join(DATA_DIR, "rag_metadata.db")

# ─── CHUNKING ────────────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))        # words
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))   # words
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# ─── API ─────────────────────────────────────────────────────────────────────
API_KEY = os.getenv("API_KEY", "")                       # empty = no auth
API_KEY_ENABLED = os.getenv("API_KEY_ENABLED", "false").lower() == "true"

# ─── CONCURRENCY ─────────────────────────────────────────────────────────────
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
MAX_FILES_PER_RAG = int(os.getenv("MAX_FILES_PER_RAG", "20"))

# ensure directories exist
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
