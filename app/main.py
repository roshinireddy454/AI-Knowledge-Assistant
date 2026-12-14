from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.routes import chat, conversations, documents, feedback, health
from app.core.exceptions import AppError, status_code_for
from app.core.logging import get_logger
from app.core.rate_limit import limiter

logger = get_logger(__name__)

app = FastAPI(
    title="AI Knowledge Assistant",
    description="A RAG + Agentic AI knowledge assistant over your own documents.",
    version="0.1.0",
)

# In-memory, per-process rate limiting keyed by client IP — same "simple now,
# swappable later" pattern as conversation memory. A Redis backend would be
# the multi-worker-safe upgrade, not needed at this project's scale.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.include_router(health.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(conversations.router)
app.include_router(feedback.router)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Known, expected failures (bad file, empty question, missing document, ...)."""
    logger.warning("handled application error | path=%s detail=%s", request.url.path, exc)
    return JSONResponse(status_code=status_code_for(exc), content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Anything unexpected (a ChromaDB failure, an LLM API error, a bug) — never
    leak the real exception or a stack trace to the client, but log it in full."""
    logger.exception("unhandled server error | path=%s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )


# Mounted LAST so it never shadows the API routes above — Starlette matches
# routes in registration order, and this Mount only catches whatever the
# routers didn't already claim (i.e. "/" and any other static asset path).
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
