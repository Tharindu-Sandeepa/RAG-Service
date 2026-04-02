"""
groq_client.py — Single point of contact with the Groq API.

Manages a key pool with automatic rotation on rate-limit errors.
All other services call groq_complete() and are unaware of key rotation.
"""
import asyncio
import logging

import groq

from config import GROQ_API_KEYS, GROQ_MODEL, GROQ_RETRY_WAIT_THRESHOLD

logger = logging.getLogger(__name__)


class AllKeysExhaustedError(Exception):
    """Raised when every key in the pool has been rate-limited."""
    pass


# ─── Key pool state ───────────────────────────────────────────────────────────
# Module-level index persists across requests so rotation is cumulative.
_current_key_index: int = 0
_key_pool_lock = asyncio.Lock()


def _num_keys() -> int:
    return len(GROQ_API_KEYS)


async def _rotate_key() -> None:
    """Advance pool index to the next key (mod pool size)."""
    global _current_key_index
    async with _key_pool_lock:
        _current_key_index = (_current_key_index + 1) % _num_keys()
    logger.warning("Groq key rotated to index %d", _current_key_index)


# ─── Public interface ─────────────────────────────────────────────────────────

async def groq_complete(messages: list, system_prompt: str) -> object:
    """
    Send a chat completion request through the Groq key pool.

    Rotation rules on HTTP 429:
      - retry-after ≤ GROQ_RETRY_WAIT_THRESHOLD  → sleep and retry same key once.
      - retry-after >  GROQ_RETRY_WAIT_THRESHOLD  → rotate immediately, retry next key.

    Returns the full Groq completion response object (OpenAI-compatible).

    Raises:
        AllKeysExhaustedError: if every key in the pool is rate-limited.
    """
    if not GROQ_API_KEYS:
        raise AllKeysExhaustedError("No GROQ_API_KEYS configured.")

    num_keys = _num_keys()
    # Keys that have been tried and confirmed rate-limited with no recovery path
    exhausted: set[int] = set()
    # Keys that have already been given their one sleep-and-retry
    slept_on: set[int] = set()
    # Allow up to 2 passes over all keys
    max_attempts = num_keys * 2 + 1

    for attempt in range(max_attempts):
        current_index = _current_key_index % num_keys
        api_key = GROQ_API_KEYS[current_index]

        try:
            client = groq.AsyncGroq(api_key=api_key)
            response = await client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
            )
            logger.info(
                "Groq completion succeeded (key index=%d, model=%s, attempt=%d)",
                current_index,
                GROQ_MODEL,
                attempt + 1,
            )
            return response

        except groq.RateLimitError as exc:
            retry_after: int = _parse_retry_after(exc)
            logger.warning(
                "Groq RateLimitError on key index %d — retry-after=%ds (attempt %d)",
                current_index,
                retry_after,
                attempt + 1,
            )

            if retry_after <= GROQ_RETRY_WAIT_THRESHOLD:
                if current_index not in slept_on:
                    # First rate-limit on this key with a short wait — sleep then retry
                    logger.info("Sleeping %ds then retrying same key.", retry_after)
                    await asyncio.sleep(retry_after)
                    slept_on.add(current_index)
                    # Loop continues — same key retried next iteration
                else:
                    # Already slept on this key and it's still rate-limited → exhausted
                    exhausted.add(current_index)
                    if len(exhausted) >= num_keys:
                        raise AllKeysExhaustedError(
                            "All Groq API keys are currently rate-limited."
                        ) from exc
                    await _rotate_key()
            else:
                # Long wait: mark exhausted and rotate immediately
                exhausted.add(current_index)
                if len(exhausted) >= num_keys:
                    raise AllKeysExhaustedError(
                        "All Groq API keys are currently rate-limited."
                    ) from exc
                await _rotate_key()

        except groq.AuthenticationError as exc:
            logger.error("Groq authentication failed for key index %d: %s", current_index, exc)
            raise

        except groq.APIStatusError as exc:
            logger.error("Groq API error: %s", exc)
            raise

    raise AllKeysExhaustedError("All Groq API keys are currently rate-limited.")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _parse_retry_after(exc: groq.RateLimitError) -> int:
    """
    Extract the retry-after value in seconds from a RateLimitError.
    Falls back to GROQ_RETRY_WAIT_THRESHOLD + 1 (force rotation) if not present.
    """
    try:
        value = (
            exc.response.headers.get("retry-after")
            or exc.response.headers.get("x-ratelimit-reset-requests")
        )
        if value is not None:
            return int(float(value))
    except Exception:
        pass
    # No header found — default to threshold+1 to trigger rotation
    return GROQ_RETRY_WAIT_THRESHOLD + 1
