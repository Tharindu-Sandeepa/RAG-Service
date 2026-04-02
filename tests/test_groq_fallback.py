"""
test_groq_fallback.py — Unit tests for Groq key-pool rotation and fallback.

All tests mock groq_client internals — no real Groq API key required.
"""
import io
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
from services.groq_client import AllKeysExhaustedError


# ─── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_test_env(tmp_path, monkeypatch):
    """Isolate filesystem paths for every test."""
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
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _make_rag_content() -> bytes:
    return b"Detailed content about machine learning and data science. " * 30


# ─── Helper: build a fake Groq response object ───────────────────────────────

def _fake_groq_response(content: str = "This is the answer.") -> MagicMock:
    response = MagicMock()
    response.id = "chatcmpl-test-001"
    response.model = "llama-3.3-70b-versatile"

    choice = MagicMock()
    choice.message.role = "assistant"
    choice.message.content = content
    choice.finish_reason = "stop"
    response.choices = [choice]

    response.usage.prompt_tokens = 50
    response.usage.completion_tokens = 20
    response.usage.total_tokens = 70
    return response


# ─── Test 1: all keys exhausted → HTTP 503 ───────────────────────────────────


@pytest.mark.asyncio
async def test_all_keys_exhausted_returns_503():
    """
    When groq_complete raises AllKeysExhaustedError,
    the /prompt endpoint must return HTTP 503.
    """
    async with _get_client() as client:
        # Create a RAG with real content so retrieval works
        create_resp = await client.post(
            "/v0/rag",
            data={"name": "Fallback Test RAG"},
            files={"files": ("doc.txt", io.BytesIO(_make_rag_content()), "text/plain")},
        )
        assert create_resp.status_code == 201
        rag_id = create_resp.json()["data"]["_id"]

        # Patch groq_complete to raise AllKeysExhaustedError
        with patch(
            "services.llm.groq_complete",
            new_callable=AsyncMock,
            side_effect=AllKeysExhaustedError("All keys rate-limited"),
        ):
            prompt_resp = await client.post(
                f"/v0/rag/{rag_id}/prompt",
                json={"prompt": "What is machine learning?"},
            )

    assert prompt_resp.status_code == 503
    body = prompt_resp.json()
    assert body["detail"]["success"] is False
    assert "rate limited" in body["detail"]["error"].lower()


# ─── Test 2: first key 429, second key succeeds → HTTP 200 + valid answer ────


@pytest.mark.asyncio
async def test_second_key_succeeds_returns_answer():
    """
    Simulate a two-key pool where key 1 is rate-limited but key 2 succeeds.
    The endpoint should return a successful answer.
    """
    import services.groq_client as gc
    import groq as groq_lib

    # Build a fake 429 error with a high retry-after (forces rotation)
    fake_rate_limit_response = MagicMock()
    fake_rate_limit_response.headers = {"retry-after": "60"}  # > threshold → rotate
    rate_limit_error = groq_lib.RateLimitError(
        message="Rate limit exceeded",
        response=fake_rate_limit_response,
        body={},
    )

    call_count = 0

    async def _side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise rate_limit_error
        return _fake_groq_response("Machine learning is a subset of AI.")

    async with _get_client() as client:
        create_resp = await client.post(
            "/v0/rag",
            data={"name": "Two Key Test RAG"},
            files={"files": ("doc.txt", io.BytesIO(_make_rag_content()), "text/plain")},
        )
        assert create_resp.status_code == 201
        rag_id = create_resp.json()["data"]["_id"]

        # Reset the module-level index and patch the key list
        gc._current_key_index = 0
        with (
            patch.object(gc, "GROQ_API_KEYS", ["fake_key_1", "fake_key_2"]),
            patch("groq.AsyncGroq") as mock_groq_cls,
        ):
            mock_instance = MagicMock()
            mock_instance.chat.completions.create = AsyncMock(side_effect=_side_effect)
            mock_groq_cls.return_value = mock_instance

            prompt_resp = await client.post(
                f"/v0/rag/{rag_id}/prompt",
                json={"prompt": "What is machine learning?"},
            )

    assert prompt_resp.status_code == 201
    body = prompt_resp.json()
    assert body["success"] is True
    assert body["data"]["answer"] is not None
    assert len(body["data"]["answer"]) > 0


# ─── Test 3: single key, short retry-after → sleep called ────────────────────


@pytest.mark.asyncio
async def test_single_key_short_retry_waits():
    """
    With a single key and retry-after ≤ threshold, groq_complete should
    call asyncio.sleep with the retry-after value before retrying the same key.
    On the second attempt the key succeeds.
    """
    import services.groq_client as gc
    import groq as groq_lib

    sleep_calls: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    fake_response = MagicMock()
    fake_response.headers = {"retry-after": "2"}  # ≤ threshold (5) → sleep & retry

    rate_limit_error = groq_lib.RateLimitError(
        message="Rate limit exceeded",
        response=fake_response,
        body={},
    )

    call_count = 0

    async def _side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise rate_limit_error
        # Second call succeeds after sleep
        return _fake_groq_response("Answer after retry.")

    # Reset global index before patching
    gc._current_key_index = 0
    with (
        patch.object(gc, "GROQ_API_KEYS", ["only_key"]),
        patch("groq.AsyncGroq") as mock_groq_cls,
        patch("services.groq_client.asyncio.sleep", side_effect=_fake_sleep),
    ):
        mock_instance = MagicMock()
        mock_instance.chat.completions.create = AsyncMock(side_effect=_side_effect)
        mock_groq_cls.return_value = mock_instance

        result = await gc.groq_complete(
            messages=[{"role": "user", "content": "Hello"}],
            system_prompt="You are helpful.",
        )

    assert call_count == 2, "Expected exactly 2 Groq calls (1 fail + 1 retry after sleep)"
    assert len(sleep_calls) == 1, "Expected asyncio.sleep to be called exactly once"
    assert sleep_calls[0] == 2, f"Expected sleep(2) but got sleep({sleep_calls[0]})"
    assert result.choices[0].message.content == "Answer after retry."
