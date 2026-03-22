import io
import os
import sys

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app


@pytest.fixture(autouse=True)
def _reset_test_env(tmp_path, monkeypatch):
    """
    Redirect all data directories to a temp directory for test isolation.
    This prevents tests from polluting the real data/ directory.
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

    # Re-initialize the database with the test path
    import storage.database as db_module
    monkeypatch.setattr(db_module, "SQLITE_PATH", test_sqlite_path)

    # Clear thread-local connection so it reconnects to the test DB
    if hasattr(db_module._local, "connection"):
        try:
            db_module._local.connection.close()
        except Exception:
            pass
        db_module._local.connection = None

    db_module.init_db()

    # Reset ChromaDB client to use test directory
    import services.ingestion as ing_module
    ing_module._chroma_client = None
    monkeypatch.setattr(ing_module, "CHROMA_DIR", test_chroma_dir)


def _get_client():
    """Create an async test client."""
    return AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    )


@pytest.mark.asyncio
async def test_health_endpoint():
    """Health check returns ok."""
    async with _get_client() as client:
        response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "rag-service"


@pytest.mark.asyncio
async def test_create_rag_success():
    """Create a RAG with a text file and verify the response shape."""
    txt_content = b"This is test knowledge content about our product. " * 20
    async with _get_client() as client:
        response = await client.post(
            "/v0/rag",
            data={"name": "Test RAG", "description": "Test description"},
            files={"files": ("test.txt", io.BytesIO(txt_content), "text/plain")},
        )
    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["data"]["name"] == "Test RAG"
    assert body["data"]["description"] == "Test description"
    assert body["data"]["chunk_count"] >= 0
    assert "_id" in body["data"]
    assert body["data"]["_id"].startswith("rag_")


@pytest.mark.asyncio
async def test_create_rag_no_files_fails():
    """Creating a RAG without files should fail with 422."""
    async with _get_client() as client:
        response = await client.post(
            "/v0/rag",
            data={"name": "No Files RAG"},
        )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_create_rag_invalid_extension():
    """Creating a RAG with an unsupported file type should fail."""
    async with _get_client() as client:
        response = await client.post(
            "/v0/rag",
            data={"name": "Bad File RAG"},
            files={"files": ("test.exe", io.BytesIO(b"binary"), "application/octet-stream")},
        )
    assert response.status_code == 422
    body = response.json()
    assert body["detail"]["success"] is False


@pytest.mark.asyncio
async def test_list_rags():
    """List endpoint returns a list."""
    async with _get_client() as client:
        response = await client.get("/v0/rag/user")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert isinstance(body["data"], list)


@pytest.mark.asyncio
async def test_get_rag_not_found():
    """Getting a non-existent RAG returns 404."""
    async with _get_client() as client:
        response = await client.get("/v0/rag/rag_doesnotexist")
    assert response.status_code == 404
    body = response.json()
    assert body["detail"]["success"] is False


@pytest.mark.asyncio
async def test_create_and_get_rag():
    """Create a RAG then retrieve it by ID."""
    txt_content = b"Knowledge about machine learning algorithms and neural networks. " * 20

    async with _get_client() as client:
        # Create
        create_resp = await client.post(
            "/v0/rag",
            data={"name": "ML Knowledge", "description": "ML docs"},
            files={"files": ("ml.txt", io.BytesIO(txt_content), "text/plain")},
        )
        assert create_resp.status_code == 201
        rag_id = create_resp.json()["data"]["_id"]

        # Get
        get_resp = await client.get(f"/v0/rag/{rag_id}")
        assert get_resp.status_code == 200
        body = get_resp.json()
        assert body["data"]["_id"] == rag_id
        assert body["data"]["name"] == "ML Knowledge"
        assert len(body["data"]["files"]) == 1


@pytest.mark.asyncio
async def test_update_rag_metadata():
    """Update RAG name and description."""
    txt_content = b"Some content for update testing. " * 20

    async with _get_client() as client:
        # Create
        create_resp = await client.post(
            "/v0/rag",
            data={"name": "Original Name"},
            files={"files": ("doc.txt", io.BytesIO(txt_content), "text/plain")},
        )
        rag_id = create_resp.json()["data"]["_id"]

        # Update
        update_resp = await client.put(
            f"/v0/rag/{rag_id}",
            data={"name": "Updated Name", "description": "New description"},
        )
        assert update_resp.status_code == 200
        body = update_resp.json()
        assert body["data"]["name"] == "Updated Name"
        assert body["data"]["description"] == "New description"


@pytest.mark.asyncio
async def test_delete_rag():
    """Create then delete a RAG and verify it's gone."""
    txt_content = b"Content to be deleted. " * 20

    async with _get_client() as client:
        # Create
        create_resp = await client.post(
            "/v0/rag",
            data={"name": "Delete Me"},
            files={"files": ("delete.txt", io.BytesIO(txt_content), "text/plain")},
        )
        rag_id = create_resp.json()["data"]["_id"]

        # Delete
        delete_resp = await client.delete(f"/v0/rag/{rag_id}")
        assert delete_resp.status_code == 200
        body = delete_resp.json()
        assert body["data"]["deleted"] is True

        # Verify 404
        get_resp = await client.get(f"/v0/rag/{rag_id}")
        assert get_resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_nonexistent_rag():
    """Deleting a non-existent RAG returns 404."""
    async with _get_client() as client:
        response = await client.delete("/v0/rag/rag_doesnotexist")
    assert response.status_code == 404


# ─── System Prompt Tests ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_create_rag_with_system_prompt():
    """Creating a RAG with a system prompt stores it correctly."""
    txt_content = b"Test content for system prompt testing. " * 20
    async with _get_client() as client:
        response = await client.post(
            "/v0/rag",
            data={
                "name": "Chatbot RAG",
                "description": "Test",
                "system_prompt": "You are a helpful assistant. {context}",
            },
            files={"files": ("test.txt", io.BytesIO(txt_content), "text/plain")},
        )
    assert response.status_code == 201
    body = response.json()
    assert body["data"]["system_prompt"] == "You are a helpful assistant. {context}"


@pytest.mark.asyncio
async def test_patch_system_prompt():
    """PATCH /system-prompt updates only the system prompt."""
    txt_content = b"Content for patch testing. " * 20
    async with _get_client() as client:
        # Create RAG
        create_resp = await client.post(
            "/v0/rag",
            data={"name": "Patch Test RAG"},
            files={"files": ("doc.txt", io.BytesIO(txt_content), "text/plain")},
        )
        rag_id = create_resp.json()["data"]["_id"]
        original_name = create_resp.json()["data"]["name"]
        original_chunks = create_resp.json()["data"]["chunk_count"]

        # PATCH system prompt
        patch_resp = await client.patch(
            f"/v0/rag/{rag_id}/system-prompt",
            json={"system_prompt": "You are Sara. {context}"},
        )
        assert patch_resp.status_code == 200
        body = patch_resp.json()
        assert body["data"]["system_prompt"] == "You are Sara. {context}"

        # Verify via GET that prompt changed but name/chunks unchanged
        get_resp = await client.get(f"/v0/rag/{rag_id}")
        rag = get_resp.json()["data"]
        assert rag["system_prompt"] == "You are Sara. {context}"
        assert rag["name"] == original_name
        assert rag["chunk_count"] == original_chunks


@pytest.mark.asyncio
async def test_get_system_prompt_endpoint():
    """GET /system-prompt returns the stored prompt."""
    txt_content = b"Content for get prompt testing. " * 20
    async with _get_client() as client:
        # Create RAG with system_prompt
        create_resp = await client.post(
            "/v0/rag",
            data={
                "name": "Prompt Get Test",
                "system_prompt": "Custom prompt here. {context}",
            },
            files={"files": ("doc.txt", io.BytesIO(txt_content), "text/plain")},
        )
        rag_id = create_resp.json()["data"]["_id"]

        # GET /system-prompt
        get_resp = await client.get(f"/v0/rag/{rag_id}/system-prompt")
        assert get_resp.status_code == 200
        body = get_resp.json()
        assert body["data"]["system_prompt"] == "Custom prompt here. {context}"
        assert body["data"]["rag_id"] == rag_id


@pytest.mark.asyncio
async def test_patch_system_prompt_not_found():
    """PATCH on nonexistent RAG returns 404."""
    async with _get_client() as client:
        response = await client.patch(
            "/v0/rag/rag_doesnotexist/system-prompt",
            json={"system_prompt": "test"},
        )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_clear_system_prompt():
    """Setting system_prompt to empty string clears it (falls back to default)."""
    txt_content = b"Content for clear prompt testing. " * 20
    async with _get_client() as client:
        # Create RAG with system_prompt
        create_resp = await client.post(
            "/v0/rag",
            data={
                "name": "Clear Prompt Test",
                "system_prompt": "Some custom prompt. {context}",
            },
            files={"files": ("doc.txt", io.BytesIO(txt_content), "text/plain")},
        )
        rag_id = create_resp.json()["data"]["_id"]

        # Clear the prompt
        patch_resp = await client.patch(
            f"/v0/rag/{rag_id}/system-prompt",
            json={"system_prompt": ""},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["data"]["system_prompt"] == ""

        # Verify it's empty
        get_resp = await client.get(f"/v0/rag/{rag_id}")
        assert get_resp.json()["data"]["system_prompt"] == ""

