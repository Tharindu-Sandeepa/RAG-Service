import logging
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone

from config import SQLITE_PATH
from utils.id_generator import generate_file_id

logger = logging.getLogger(__name__)

# Thread-local storage for SQLite connections
_local = threading.local()


def _get_connection() -> sqlite3.Connection:
    """Get a thread-local SQLite connection with WAL mode enabled."""
    if not hasattr(_local, "connection") or _local.connection is None:
        conn = sqlite3.connect(
            SQLITE_PATH,
            check_same_thread=False,
            isolation_level=None,  # autocommit by default
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA cache_size=-64000")  # 64MB cache
        conn.execute("PRAGMA foreign_keys=ON")
        _local.connection = conn
    return _local.connection


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _row_to_dict(row: sqlite3.Row | None) -> dict | None:
    """Convert a sqlite3.Row to a plain dict."""
    if row is None:
        return None
    return dict(row)


def init_db() -> None:
    """Create tables if they don't exist. Called once at startup."""
    conn = _get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS rags (
            id            TEXT PRIMARY KEY,
            name          TEXT NOT NULL,
            description   TEXT DEFAULT '',
            system_prompt TEXT DEFAULT '',
            chunk_count   INTEGER DEFAULT 0,
            file_count    INTEGER DEFAULT 0,
            created_at    TEXT NOT NULL,
            updated_at    TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS rag_files (
            id            TEXT PRIMARY KEY,
            rag_id        TEXT NOT NULL,
            filename      TEXT NOT NULL,
            original_name TEXT NOT NULL,
            file_path     TEXT NOT NULL,
            file_size_bytes INTEGER DEFAULT 0,
            mime_type     TEXT DEFAULT '',
            chunk_count   INTEGER DEFAULT 0,
            uploaded_at   TEXT NOT NULL,
            FOREIGN KEY (rag_id) REFERENCES rags(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_rag_files_rag_id ON rag_files(rag_id);
    """)

    # Migration: add system_prompt column if it does not exist yet
    cursor = conn.execute("PRAGMA table_info(rags)")
    columns = [row[1] for row in cursor.fetchall()]
    if "system_prompt" not in columns:
        conn.execute("ALTER TABLE rags ADD COLUMN system_prompt TEXT DEFAULT ''")
        conn.execute("COMMIT")
        logger.info("Migrated: added system_prompt column to rags table")

    logger.info("Database tables initialized at %s", SQLITE_PATH)


def create_rag(id: str, name: str, description: str,
               system_prompt: str = "") -> dict:
    """Insert a new RAG row. Returns the created row as a dict."""
    conn = _get_connection()
    now = _now_iso()
    conn.execute(
        """
        INSERT INTO rags (id, name, description, system_prompt, chunk_count, file_count, created_at, updated_at)
        VALUES (?, ?, ?, ?, 0, 0, ?, ?)
        """,
        (id, name, description or "", system_prompt or "", now, now),
    )
    return {
        "_id": id,
        "name": name,
        "description": description or "",
        "system_prompt": system_prompt or "",
        "chunk_count": 0,
        "file_count": 0,
        "created_at": now,
        "updated_at": now,
    }


def get_rag_by_id(rag_id: str) -> dict | None:
    """Return a RAG record with its files. Returns None if not found."""
    conn = _get_connection()
    row = conn.execute("SELECT * FROM rags WHERE id = ?", (rag_id,)).fetchone()
    if row is None:
        return None

    rag = dict(row)
    rag["_id"] = rag.pop("id")

    # Fetch associated files
    files = conn.execute(
        "SELECT * FROM rag_files WHERE rag_id = ? ORDER BY uploaded_at",
        (rag_id,),
    ).fetchall()
    rag["files"] = [dict(f) for f in files]
    return rag


def list_rags() -> list[dict]:
    """Return all RAGs with summary info."""
    conn = _get_connection()
    rows = conn.execute(
        "SELECT id, name, description, system_prompt, chunk_count, file_count, created_at, updated_at "
        "FROM rags ORDER BY created_at DESC"
    ).fetchall()

    result = []
    for row in rows:
        d = dict(row)
        d["_id"] = d.pop("id")
        result.append(d)
    return result


def update_rag_meta(rag_id: str, name: str | None, description: str | None,
                    system_prompt: str | None = None) -> dict:
    """Update name/description/system_prompt. Only updates provided fields."""
    conn = _get_connection()
    now = _now_iso()

    sets: list[str] = ["updated_at = ?"]
    params: list = [now]

    if name is not None:
        sets.append("name = ?")
        params.append(name)
    if description is not None:
        sets.append("description = ?")
        params.append(description)
    if system_prompt is not None:
        sets.append("system_prompt = ?")
        params.append(system_prompt)

    params.append(rag_id)
    conn.execute(
        f"UPDATE rags SET {', '.join(sets)} WHERE id = ?",
        params,
    )
    return get_rag_by_id(rag_id)


def update_system_prompt(rag_id: str, system_prompt: str) -> dict | None:
    """
    Update only the system_prompt field for a RAG.
    Also updates updated_at timestamp.
    Returns the updated RAG dict (with files), or None if not found.
    """
    conn = _get_connection()
    now = _now_iso()
    conn.execute(
        "UPDATE rags SET system_prompt = ?, updated_at = ? WHERE id = ?",
        (system_prompt, now, rag_id),
    )
    return get_rag_by_id(rag_id)


def add_rag_file(
    rag_id: str,
    filename: str,
    original_name: str,
    file_path: str,
    file_size_bytes: int,
    mime_type: str,
    chunk_count: int,
) -> dict:
    """Insert a rag_files row. Increments rag chunk_count and file_count."""
    conn = _get_connection()
    file_id = generate_file_id()
    now = _now_iso()

    conn.execute(
        """
        INSERT INTO rag_files (id, rag_id, filename, original_name, file_path,
                               file_size_bytes, mime_type, chunk_count, uploaded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (file_id, rag_id, filename, original_name, file_path,
         file_size_bytes, mime_type, chunk_count, now),
    )

    # Update parent RAG counts
    conn.execute(
        """
        UPDATE rags
        SET chunk_count = chunk_count + ?,
            file_count  = file_count + 1,
            updated_at  = ?
        WHERE id = ?
        """,
        (chunk_count, now, rag_id),
    )

    return {
        "id": file_id,
        "rag_id": rag_id,
        "filename": filename,
        "original_name": original_name,
        "file_path": file_path,
        "file_size_bytes": file_size_bytes,
        "mime_type": mime_type,
        "chunk_count": chunk_count,
        "uploaded_at": now,
    }


def delete_rag(rag_id: str) -> bool:
    """Delete a RAG and all its rag_files rows. Returns True if deleted."""
    conn = _get_connection()

    # Check existence
    row = conn.execute("SELECT id FROM rags WHERE id = ?", (rag_id,)).fetchone()
    if row is None:
        return False

    # CASCADE deletes rag_files rows automatically (foreign_keys=ON)
    conn.execute("DELETE FROM rag_files WHERE rag_id = ?", (rag_id,))
    conn.execute("DELETE FROM rags WHERE id = ?", (rag_id,))
    logger.info("Deleted RAG %s from database", rag_id)
    return True


def get_rag_files(rag_id: str) -> list[dict]:
    """Return all files for a RAG."""
    conn = _get_connection()
    rows = conn.execute(
        "SELECT * FROM rag_files WHERE rag_id = ? ORDER BY uploaded_at",
        (rag_id,),
    ).fetchall()
    return [dict(r) for r in rows]
