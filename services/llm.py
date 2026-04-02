import logging

import groq as groq_lib
from fastapi import HTTPException

from services.groq_client import groq_complete, AllKeysExhaustedError

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """You are a helpful and precise assistant. Answer the user's question using ONLY the context provided below. 

Rules:
- If the answer is not clearly present in the context, say "I don't have enough information in the provided documents to answer that."
- Do not make up information or use knowledge outside the context.
- Be concise and direct.
- If relevant, reference which document the information came from.

CONTEXT:
{context}"""


async def complete(
    prompt: str,
    context_chunks: list[dict],
    model: str | None = None,
    system_prompt: str | None = None,
) -> dict:
    """
    Call the LLM with the retrieved context and user prompt.

    Args:
        system_prompt: Custom system prompt. Use {context} placeholder to
            control where retrieved chunks are injected. If omitted,
            context is appended at the end.

    Returns a dict with model response, choices, and usage info.
    """
    # 1. Build context string from chunks
    context_parts = []
    for chunk in context_chunks:
        source = chunk.get("source", "unknown")
        text = chunk.get("text", "")
        context_parts.append(f"[Source: {source}]\n{text}")

    context_string = "\n\n---\n\n".join(context_parts)

    # 2. Resolve which system prompt to use
    active_prompt = system_prompt if system_prompt else DEFAULT_SYSTEM_PROMPT

    # Inject context — replace {context} placeholder if present, else append
    if "{context}" in active_prompt:
        final_system = active_prompt.replace("{context}", context_string)
    else:
        final_system = active_prompt + f"\n\nCONTEXT:\n{context_string}"

    # 3. Build messages
    messages = [
        {"role": "system", "content": final_system},
        {"role": "user", "content": prompt},
    ]

    # 4. Call Groq (async) via key pool
    try:
        logger.info("Calling Groq with %d context chunks", len(context_chunks))

        response = await groq_complete(messages=messages, system_prompt=final_system)

        # 5. Build response dict (Groq SDK is OpenAI-compatible)
        result = {
            "id": response.id,
            "model": response.model,
            "choices": [
                {
                    "message": {
                        "role": choice.message.role,
                        "content": choice.message.content,
                    },
                    "finish_reason": choice.finish_reason,
                }
                for choice in response.choices
            ],
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
        }

        logger.info(
            "Groq response received: %d total tokens",
            result["usage"]["total_tokens"],
        )
        return result

    except AllKeysExhaustedError as e:
        logger.error("All Groq API keys are rate-limited: %s", e)
        raise HTTPException(
            status_code=503,
            detail={
                "error": "All Groq API keys are currently rate limited. Try again shortly.",
                "success": False,
            },
        )
    except groq_lib.AuthenticationError as e:
        logger.error("Groq authentication failed: %s", e)
        raise HTTPException(
            status_code=401,
            detail={"error": "Groq authentication failed. Check your API key.", "success": False},
        )
    except groq_lib.APIStatusError as e:
        logger.error("Groq API error: %s", e)
        raise HTTPException(
            status_code=502,
            detail={"error": f"Groq API error: {str(e)}", "success": False},
        )
    except Exception as e:
        logger.error("LLM call failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"error": f"LLM error: {str(e)}", "success": False},
        )
