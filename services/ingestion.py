from __future__ import annotations

import asyncio
import logging

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, EMBED_MODEL
from utils.chunker import chunk_text
from utils.file_parser import get_mime_type, parse_file

logger = logging.getLogger(__name__)

# ─── Singleton: Embedding Model ──────────────────────────────────────────────
_embed_model: SentenceTransformer | None = None


def get_embed_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it for every request."""
    global _embed_model
    if _embed_model is None:
        logger.info("Loading embedding model: %s", EMBED_MODEL)
        _embed_model = SentenceTransformer(EMBED_MODEL)
        logger.info("Embedding model loaded successfully")
    return _embed_model


# ─── Singleton: ChromaDB Client ──────────────────────────────────────────────
_chroma_client: chromadb.PersistentClient | None = None


def get_chroma_client() -> chromadb.PersistentClient:
    """Get or create the ChromaDB persistent client singleton."""
    global _chroma_client
    if _chroma_client is None:
        logger.info("Initializing ChromaDB client at: %s", CHROMA_DIR)
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
        logger.info("ChromaDB client initialized")
    return _chroma_client


def get_or_create_collection(rag_id: str):
    """Each RAG gets its own ChromaDB collection named by its ID."""
    return get_chroma_client().get_or_create_collection(
        name=rag_id,
        metadata={"hnsw:space": "cosine"},
    )


def delete_collection(rag_id: str) -> None:
    """Delete the ChromaDB collection for a RAG. Called on RAG delete."""
    try:
        get_chroma_client().delete_collection(name=rag_id)
        logger.info("Deleted ChromaDB collection for RAG %s", rag_id)
    except Exception:
        pass  # collection may not exist if ingestion never completed


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """
    Synchronous embedding function designed to run in a thread pool.
    Encodes all chunks at once using batch encoding for speed.
    Returns list of embedding vectors (as Python lists, not numpy arrays).
    """
    model = get_embed_model()
    embeddings = model.encode(chunks, batch_size=32, show_progress_bar=False)
    return embeddings.tolist()


async def ingest_file(
    rag_id: str,
    file_path: str,
    file_id: str,
    original_name: str,
) -> int:
    """
    Full ingestion pipeline for a single file.
    Returns the number of chunks successfully embedded and stored.

    Steps:
    1. Determine mime_type from file extension
    2. Parse file → raw text
    3. Chunk text → list of chunks
    4. Embed chunks in thread pool (CPU-bound)
    5. Batch upsert to ChromaDB
    """
    # 1. Determine mime type
    mime_type = get_mime_type(file_path)

    # 2. Parse file
    logger.info("Parsing file: %s (mime: %s)", original_name, mime_type)
    text = parse_file(file_path, mime_type)
    if not text or not text.strip():
        logger.warning("No text extracted from file: %s", original_name)
        return 0

    # 3. Chunk text
    chunks = chunk_text(text)
    if not chunks:
        logger.warning("No chunks generated from file: %s", original_name)
        return 0

    logger.info("File '%s' → %d chunks", original_name, len(chunks))

    # 4. Embed chunks in thread pool (CPU-bound operation)
    loop = asyncio.get_event_loop()
    embeddings = await loop.run_in_executor(None, embed_chunks, chunks)

    # 5. Get or create ChromaDB collection
    collection = get_or_create_collection(rag_id)

    # 6. Batch upsert to ChromaDB in groups of 100
    batch_size = 100
    for batch_start in range(0, len(chunks), batch_size):
        batch_end = min(batch_start + batch_size, len(chunks))

        batch_ids = [
            f"{file_id}_chunk_{i}" for i in range(batch_start, batch_end)
        ]
        batch_embeddings = embeddings[batch_start:batch_end]
        batch_documents = chunks[batch_start:batch_end]
        batch_metadatas = [
            {
                "source": original_name,
                "rag_id": rag_id,
                "chunk_index": i,
                "file_id": file_id,
            }
            for i in range(batch_start, batch_end)
        ]

        collection.upsert(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=batch_documents,
            metadatas=batch_metadatas,
        )

    logger.info(
        "Ingested file '%s': %d chunks embedded and stored",
        original_name,
        len(chunks),
    )
    return len(chunks)
