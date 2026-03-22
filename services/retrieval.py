import asyncio
import logging

from config import TOP_K_RESULTS
from services.ingestion import get_chroma_client, get_embed_model

logger = logging.getLogger(__name__)


def _embed_query(query: str) -> list[float]:
    """Synchronous query embedding, designed to run in a thread pool."""
    model = get_embed_model()
    embedding = model.encode(query, show_progress_bar=False)
    return embedding.tolist()


async def retrieve_chunks(
    rag_id: str,
    query: str,
    top_k: int = TOP_K_RESULTS,
) -> list[dict]:
    """
    Embed the query and find the most similar chunks in the RAG's collection.

    Returns list of dicts:
    [
      {
        "text": "the chunk text",
        "source": "original_filename.pdf",
        "chunk_index": 3,
        "score": 0.91
      }
    ]
    """
    # 1. Embed the query in thread pool (CPU-bound)
    loop = asyncio.get_event_loop()
    query_vec = await loop.run_in_executor(None, _embed_query, query)

    # 2. Get the ChromaDB collection
    client = get_chroma_client()
    try:
        collection = client.get_collection(name=rag_id)
    except Exception:
        logger.error("ChromaDB collection not found for RAG %s", rag_id)
        return []

    # 3. Clamp n_results to collection size
    count = collection.count()
    if count == 0:
        logger.warning("Collection for RAG %s is empty", rag_id)
        return []

    n_results = min(top_k, count)

    # 4. Query ChromaDB
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    # 5. Build response with similarity scores
    chunks: list[dict] = []
    if results and results["documents"] and results["documents"][0]:
        documents = results["documents"][0]
        metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(documents)
        distances = results["distances"][0] if results["distances"] else [0.0] * len(documents)

        for doc, meta, dist in zip(documents, metadatas, distances):
            # Convert cosine distance to similarity: score = 1 - distance
            score = round(1.0 - dist, 4)
            chunks.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "score": score,
            })

    # Sort by highest score first
    chunks.sort(key=lambda c: c["score"], reverse=True)

    logger.info(
        "Retrieved %d chunks for RAG %s (query: '%s...')",
        len(chunks),
        rag_id,
        query[:50],
    )
    return chunks
