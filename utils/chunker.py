import logging

from config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping word-based chunks.

    Algorithm:
    1. Split text into words by whitespace
    2. Slide a window of `chunk_size` words, stepping by (chunk_size - overlap)
    3. Join each window back into a string
    4. Skip chunks with fewer than 10 words (too small to be useful)
    5. Return list of chunk strings
    """
    words = text.split()
    if not words:
        return []

    step = max(chunk_size - overlap, 1)
    chunks: list[str] = []

    for i in range(0, len(words), step):
        window = words[i : i + chunk_size]
        chunk = " ".join(window)

        # Skip chunks that are too small to be useful
        if len(window) < 10:
            continue

        chunks.append(chunk)

        # If we've consumed all words, stop
        if i + chunk_size >= len(words):
            break

    logger.debug("Chunked %d words into %d chunks (size=%d, overlap=%d)",
                 len(words), len(chunks), chunk_size, overlap)
    return chunks
