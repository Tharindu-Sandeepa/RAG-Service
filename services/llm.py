import logging

import litellm
from fastapi import HTTPException

from config import LLM_MODEL, LLM_API_KEY, LLM_API_BASE, LLM_MAX_TOKENS, LLM_TEMPERATURE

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

    # 3. Call LLM (async)
    selected_model = model or LLM_MODEL

    try:
        logger.info("Calling LLM (%s) with %d context chunks", selected_model, len(context_chunks))

        response = await litellm.acompletion(
            model=selected_model,
            api_key=LLM_API_KEY,
            api_base=LLM_API_BASE,
            messages=messages,
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
        )

        # 4. Build response dict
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
            "LLM response received: %d total tokens",
            result["usage"]["total_tokens"],
        )
        return result

    except litellm.exceptions.AuthenticationError as e:
        logger.error("LLM authentication failed: %s", e)
        raise HTTPException(
            status_code=401,
            detail={"error": "LLM authentication failed. Check your API key.", "success": False},
        )
    except litellm.exceptions.RateLimitError as e:
        logger.error("LLM rate limit exceeded: %s", e)
        raise HTTPException(
            status_code=429,
            detail={"error": "LLM rate limit exceeded. Please try again later.", "success": False},
        )
    except litellm.exceptions.ServiceUnavailableError as e:
        logger.error("LLM service unavailable: %s", e)
        raise HTTPException(
            status_code=503,
            detail={"error": "LLM service is temporarily unavailable.", "success": False},
        )
    except Exception as e:
        logger.error("LLM call failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"error": f"LLM error: {str(e)}", "success": False},
        )
