from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from config import API_KEY, API_KEY_ENABLED


class APIKeyMiddleware(BaseHTTPMiddleware):
    """
    Optional API key authentication middleware.

    When API_KEY_ENABLED=true:
    - Check for 'X-API-Key' header OR 'api_key' query parameter
    - If missing or wrong → HTTP 401
    - Skip auth for GET /health and GET /docs and GET /openapi.json

    When API_KEY_ENABLED=false:
    - Pass all requests through
    """

    EXEMPT_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    async def dispatch(self, request: Request, call_next):
        if not API_KEY_ENABLED or request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        api_key = (
            request.headers.get("X-API-Key")
            or request.query_params.get("api_key")
        )

        if not api_key or api_key != API_KEY:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
            )

        return await call_next(request)
