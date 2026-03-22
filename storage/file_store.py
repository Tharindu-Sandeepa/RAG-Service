import logging
import os
import re
import time

import aiofiles
from fastapi import UploadFile

from config import UPLOADS_DIR, MAX_UPLOAD_SIZE_MB

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv"}


def _sanitize_filename(name: str) -> str:
    """Sanitize a filename: keep only alphanumeric, underscores, dots, hyphens."""
    # Replace spaces with underscores
    name = name.replace(" ", "_")
    # Remove anything that's not alphanumeric, underscore, dot, or hyphen
    name = re.sub(r"[^\w.\-]", "", name)
    # Collapse multiple underscores/dots
    name = re.sub(r"[_]{2,}", "_", name)
    name = re.sub(r"[.]{2,}", ".", name)
    return name or "unnamed_file"


def _validate_extension(filename: str) -> bool:
    """Check if the file extension is allowed."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def get_rag_directory(rag_id: str) -> str:
    """Return the path to a RAG's upload directory."""
    return os.path.join(UPLOADS_DIR, rag_id)


async def save_upload(rag_id: str, file: UploadFile) -> dict:
    """
    Save an uploaded file to disk.
    - Create data/uploads/<rag_id>/ if it doesn't exist
    - Generate a unique filename: <timestamp>_<original_name>
    - Stream write the file to avoid loading it fully into memory
    - Return: { filename, original_name, file_path, file_size_bytes, mime_type }
    """
    original_name = file.filename or "unnamed_file"

    # Validate extension
    if not _validate_extension(original_name):
        ext = os.path.splitext(original_name)[1].lower()
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Build unique filename
    timestamp_ms = int(time.time() * 1000)
    sanitized_name = _sanitize_filename(original_name)
    unique_filename = f"{timestamp_ms}_{sanitized_name}"

    # Ensure destination directory exists
    rag_dir = get_rag_directory(rag_id)
    os.makedirs(rag_dir, exist_ok=True)

    dest_path = os.path.join(rag_dir, unique_filename)

    # Stream-write in 64KB chunks
    file_size = 0
    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    async with aiofiles.open(dest_path, "wb") as f:
        while chunk := await file.read(1024 * 64):  # 64KB chunks
            file_size += len(chunk)
            if file_size > max_bytes:
                # Clean up the partial file
                await f.close()
                os.remove(dest_path)
                raise ValueError(
                    f"File '{original_name}' exceeds maximum size of "
                    f"{MAX_UPLOAD_SIZE_MB}MB"
                )
            await f.write(chunk)

    # Determine MIME type
    mime_type = file.content_type or ""
    if not mime_type:
        ext = os.path.splitext(original_name)[1].lower()
        mime_map = {
            ".pdf": "application/pdf",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".txt": "text/plain",
            ".csv": "text/csv",
        }
        mime_type = mime_map.get(ext, "application/octet-stream")

    logger.info("Saved file '%s' (%d bytes) to %s", original_name, file_size, dest_path)

    return {
        "filename": unique_filename,
        "original_name": original_name,
        "file_path": dest_path,
        "file_size_bytes": file_size,
        "mime_type": mime_type,
    }


def delete_rag_files(rag_id: str) -> None:
    """
    Delete the entire data/uploads/<rag_id>/ directory and all files in it.
    Called when a RAG is deleted.
    """
    import shutil

    rag_dir = get_rag_directory(rag_id)
    if os.path.exists(rag_dir):
        shutil.rmtree(rag_dir)
        logger.info("Deleted upload directory for RAG %s", rag_id)
    else:
        logger.debug("No upload directory found for RAG %s", rag_id)
