import io
import os
import sys

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app


@pytest.fixture(autouse=True)
def _reset_test_env(tmp_path, monkeypatch):
    """
    Redirect all data directories to a temp directory for test isolation.
    """
    import config

    test_data_dir = str(tmp_path / "data")
    test_uploads_dir = os.path.join(test_data_dir, "uploads")
    test_chroma_dir = os.path.join(test_data_dir, "chroma_db")
    test_sqlite_path = os.path.join(test_data_dir, "test_rag_metadata.db")

    os.makedirs(test_uploads_dir, exist_ok=True)
    os.makedirs(test_chroma_dir, exist_ok=True)

    monkeypatch.setattr(config, "DATA_DIR", test_data_dir)
    monkeypatch.setattr(config, "UPLOADS_DIR", test_uploads_dir)
    monkeypatch.setattr(config, "CHROMA_DIR", test_chroma_dir)
    monkeypatch.setattr(config, "SQLITE_PATH", test_sqlite_path)

    import storage.database as db_module
    monkeypatch.setattr(db_module, "SQLITE_PATH", test_sqlite_path)

    if hasattr(db_module._local, "connection"):
        try:
            db_module._local.connection.close()
        except Exception:
            pass
        db_module._local.connection = None

    db_module.init_db()

    import services.ingestion as ing_module
    ing_module._chroma_client = None
    monkeypatch.setattr(ing_module, "CHROMA_DIR", test_chroma_dir)


def _get_client():
    return AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    )


@pytest.mark.asyncio
async def test_prompt_on_nonexistent_rag():
    """Prompt on a RAG that doesn't exist should 404."""
    async with _get_client() as client:
        response = await client.post(
            "/v0/rag/rag_doesnotexist/prompt",
            json={"prompt": "What is the meaning of life?"},
        )
    assert response.status_code == 404
    body = response.json()
    assert body["detail"]["success"] is False


@pytest.mark.asyncio
async def test_prompt_on_empty_rag():
    """
    Prompt on a RAG with no chunks should 422.
    We create a RAG with an empty text file (which produces 0 chunks).
    """
    async with _get_client() as client:
        # Create RAG with an empty text file
        empty_content = b""
        create_resp = await client.post(
            "/v0/rag",
            data={"name": "Empty RAG"},
            files={"files": ("empty.txt", io.BytesIO(empty_content), "text/plain")},
        )
        assert create_resp.status_code == 201
        rag_id = create_resp.json()["data"]["_id"]

        # Attempt prompt — should fail with 422
        prompt_resp = await client.post(
            f"/v0/rag/{rag_id}/prompt",
            json={"prompt": "Tell me something"},
        )
        assert prompt_resp.status_code == 422
        body = prompt_resp.json()
        assert body["detail"]["success"] is False


@pytest.mark.asyncio
async def test_prompt_missing_body():
    """Prompt without a body should fail validation."""
    async with _get_client() as client:
        response = await client.post(
            "/v0/rag/rag_test123/prompt",
            json={},
        )
    assert response.status_code == 422
