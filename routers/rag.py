import logging
import os
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from config import MAX_FILES_PER_RAG, TOP_K_RESULTS
from services import ingestion, llm
from services.retrieval import retrieve_chunks
from storage.database import (
    add_rag_file,
    create_rag,
    delete_rag,
    get_rag_by_id,
    list_rags,
    update_rag_meta,
    update_system_prompt,
)
from storage.file_store import (
    ALLOWED_EXTENSIONS,
    delete_rag_files,
    save_upload,
)
from utils.id_generator import generate_file_id, generate_rag_id

logger = logging.getLogger(__name__)

router = APIRouter(tags=["RAG"])


# ─── Pydantic Models ─────────────────────────────────────────────────────────


class PromptRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The question or prompt to answer",
    )
    model: Optional[str] = Field(
        None, description="Override the default LLM model"
    )
    system_prompt: Optional[str] = Field(
        None,
        description="Override the RAG's stored system prompt for this "
                    "single request only. Does not save to database.",
        max_length=10000,
    )


class SystemPromptRequest(BaseModel):
    system_prompt: str = Field(
        ...,
        description="The system prompt for this RAG. Use {context} as a "
                    "placeholder where retrieved chunks will be injected. "
                    "If {context} is omitted, context is appended at the end.",
        max_length=10000,
    )


# ─── Helper ──────────────────────────────────────────────────────────────────


def _validate_file_extension(filename: str) -> bool:
    """Check if a file has an allowed extension."""
    ext = os.path.splitext(filename or "")[1].lower()
    return ext in ALLOWED_EXTENSIONS


# ─── POST /v0/rag — Create RAG ───────────────────────────────────────────────


@router.post("/rag", status_code=201)
async def create_rag_endpoint(
    name: str = Form(..., min_length=1, max_length=200),
    description: str = Form("", max_length=1000),
    system_prompt: str = Form("", max_length=10000),
    files: list[UploadFile] = File(...),
):
    """Create a new RAG with uploaded knowledge files."""

    # Validate at least 1 file
    if not files or len(files) == 0:
        raise HTTPException(
            status_code=422,
            detail={"error": "At least one file is required", "success": False},
        )

    # Validate file count
    if len(files) > MAX_FILES_PER_RAG:
        raise HTTPException(
            status_code=422,
            detail={
                "error": f"Maximum {MAX_FILES_PER_RAG} files per RAG",
                "success": False,
            },
        )

    # Validate file extensions
    for f in files:
        if not _validate_file_extension(f.filename):
            ext = os.path.splitext(f.filename or "")[1].lower()
            raise HTTPException(
                status_code=422,
                detail={
                    "error": f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
                    "success": False,
                },
            )

    # Generate RAG ID and create DB record
    rag_id = generate_rag_id()
    create_rag(rag_id, name, description, system_prompt)
    logger.info("Created RAG '%s' (id: %s)", name, rag_id)

    # Process each file
    for upload_file in files:
        try:
            # Save to disk
            file_info = await save_upload(rag_id, upload_file)

            # Generate file ID
            file_id = generate_file_id()

            # Ingest: parse → chunk → embed → store
            chunk_count = await ingestion.ingest_file(
                rag_id=rag_id,
                file_path=file_info["file_path"],
                file_id=file_id,
                original_name=file_info["original_name"],
            )

            # Record in database
            add_rag_file(
                rag_id=rag_id,
                filename=file_info["filename"],
                original_name=file_info["original_name"],
                file_path=file_info["file_path"],
                file_size_bytes=file_info["file_size_bytes"],
                mime_type=file_info["mime_type"],
                chunk_count=chunk_count,
            )

            logger.info(
                "Processed file '%s': %d chunks",
                file_info["original_name"],
                chunk_count,
            )

        except Exception as e:
            logger.error(
                "Failed to process file '%s': %s",
                upload_file.filename,
                e,
                exc_info=True,
            )
            # Continue with other files — don't fail the whole request

    # Return the full RAG object
    rag = get_rag_by_id(rag_id)
    return JSONResponse(
        status_code=201,
        content={"data": rag, "success": True},
    )


# ─── GET /v0/rag/user — List All RAGs ────────────────────────────────────────
# IMPORTANT: This route MUST be registered before /rag/{rag_id}


@router.get("/rag/user")
async def list_rags_endpoint():
    """List all RAGs with summary information."""
    rags = list_rags()
    return JSONResponse(
        status_code=200,
        content={"data": rags, "success": True},
    )


# ─── System Prompt Endpoints ────────────────────────────────────────────────
# IMPORTANT: These must be registered BEFORE /rag/{rag_id} to avoid
# FastAPI matching "system-prompt" as a rag_id path parameter.


@router.get("/rag/{rag_id}/system-prompt")
async def get_system_prompt(rag_id: str):
    """Return the current system prompt for a RAG."""
    rag = get_rag_by_id(rag_id)
    if not rag:
        raise HTTPException(
            status_code=404,
            detail={"error": "RAG not found", "success": False},
        )
    return JSONResponse(
        status_code=200,
        content={
            "data": {
                "rag_id": rag_id,
                "system_prompt": rag["system_prompt"],
                "updated_at": rag["updated_at"],
            },
            "success": True,
        },
    )


@router.patch("/rag/{rag_id}/system-prompt")
async def patch_system_prompt(rag_id: str, body: SystemPromptRequest):
    """
    Update only the system prompt for a RAG.
    Does not affect files, chunks, or any other field.
    """
    rag = get_rag_by_id(rag_id)
    if not rag:
        raise HTTPException(
            status_code=404,
            detail={"error": "RAG not found", "success": False},
        )

    updated = update_system_prompt(rag_id, body.system_prompt)
    return JSONResponse(
        status_code=200,
        content={
            "data": {
                "rag_id": rag_id,
                "system_prompt": updated["system_prompt"],
                "updated_at": updated["updated_at"],
            },
            "success": True,
        },
    )


# ─── GET /v0/rag/{rag_id} — Get RAG by ID ────────────────────────────────────


@router.get("/rag/{rag_id}")
async def get_rag_endpoint(rag_id: str):
    """Get a specific RAG by its ID, including file details."""
    rag = get_rag_by_id(rag_id)
    if rag is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RAG not found", "success": False},
        )
    return JSONResponse(
        status_code=200,
        content={"data": rag, "success": True},
    )


# ─── PUT /v0/rag/{rag_id} — Update RAG ───────────────────────────────────────


@router.put("/rag/{rag_id}")
async def update_rag_endpoint(
    rag_id: str,
    name: Optional[str] = Form(None, max_length=200),
    description: Optional[str] = Form(None, max_length=1000),
    system_prompt: Optional[str] = Form(None, max_length=10000),
    files: Optional[list[UploadFile]] = File(None),
):
    """Update a RAG's metadata and/or add new files."""

    # Verify RAG exists
    existing = get_rag_by_id(rag_id)
    if existing is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RAG not found", "success": False},
        )

    # Update metadata if provided
    if name is not None or description is not None or system_prompt is not None:
        update_rag_meta(rag_id, name, description, system_prompt)
        logger.info("Updated metadata for RAG %s", rag_id)

    # Process new files if provided (APPEND, not replace)
    if files:
        # Validate file extensions
        for f in files:
            if not _validate_file_extension(f.filename):
                ext = os.path.splitext(f.filename or "")[1].lower()
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
                        "success": False,
                    },
                )

        for upload_file in files:
            try:
                file_info = await save_upload(rag_id, upload_file)
                file_id = generate_file_id()

                chunk_count = await ingestion.ingest_file(
                    rag_id=rag_id,
                    file_path=file_info["file_path"],
                    file_id=file_id,
                    original_name=file_info["original_name"],
                )

                add_rag_file(
                    rag_id=rag_id,
                    filename=file_info["filename"],
                    original_name=file_info["original_name"],
                    file_path=file_info["file_path"],
                    file_size_bytes=file_info["file_size_bytes"],
                    mime_type=file_info["mime_type"],
                    chunk_count=chunk_count,
                )

                logger.info(
                    "Added file '%s' to RAG %s: %d chunks",
                    file_info["original_name"],
                    rag_id,
                    chunk_count,
                )
            except Exception as e:
                logger.error(
                    "Failed to process file '%s': %s",
                    upload_file.filename,
                    e,
                    exc_info=True,
                )

    # Return updated RAG
    rag = get_rag_by_id(rag_id)
    return JSONResponse(
        status_code=200,
        content={"data": rag, "success": True},
    )


# ─── DELETE /v0/rag/{rag_id} — Delete RAG ────────────────────────────────────


@router.delete("/rag/{rag_id}")
async def delete_rag_endpoint(rag_id: str):
    """Delete a RAG, its ChromaDB collection, and all uploaded files."""

    # Verify RAG exists
    existing = get_rag_by_id(rag_id)
    if existing is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RAG not found", "success": False},
        )

    # Delete in order: ChromaDB → disk files → SQLite
    # This ensures no orphan data if any step fails
    ingestion.delete_collection(rag_id)
    delete_rag_files(rag_id)
    delete_rag(rag_id)

    logger.info("Deleted RAG %s", rag_id)

    return JSONResponse(
        status_code=200,
        content={
            "data": {"deleted": True, "_id": rag_id},
            "success": True,
        },
    )


# ─── POST /v0/rag/{rag_id}/prompt — Prompt Completion ────────────────────────


@router.post("/rag/{rag_id}/prompt", status_code=201)
async def prompt_completion_endpoint(
    rag_id: str,
    body: PromptRequest,
):
    """Send a prompt to a specific RAG and receive an answer grounded in its documents."""

    # 1. Verify RAG exists
    rag = get_rag_by_id(rag_id)
    if rag is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RAG not found", "success": False},
        )

    # 2. Verify RAG has chunks
    if rag.get("chunk_count", 0) == 0:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "RAG has no indexed content. Upload files first.",
                "success": False,
            },
        )

    # 3. Retrieve context chunks
    chunks = await retrieve_chunks(rag_id, body.prompt, TOP_K_RESULTS)

    # 4. Resolve system prompt priority:
    #    per-request override → RAG's stored prompt → default (None)
    effective_system_prompt = (
        body.system_prompt          # per-request override (not saved)
        or rag.get("system_prompt") # stored on the RAG
        or None                     # use llm.py default
    )

    # 5. Call LLM
    completion = await llm.complete(
        prompt=body.prompt,
        context_chunks=chunks,
        model=body.model,
        system_prompt=effective_system_prompt,
    )

    # 6. Return completion + sources
    return JSONResponse(
        status_code=201,
        content={
            "data": {
                "completion": completion,
                "sources": chunks,
                "rag_id": rag_id,
                "model_used": body.model or "llama-3.3-70b-versatile",
            },
            "success": True,
        },
    )
