"""
FastAPI application entry point.

Start the server:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

With a custom port from .env:
    uvicorn backend.main:app --reload --host $API_HOST --port $API_PORT

Interactive API docs:  http://localhost:8000/docs
Health check:          http://localhost:8000/api/v1/health
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.api.routes import router

# ── Logging ──────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── Application ───────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ASTRID — Autonomous Space Technical Retrieval & Inspection Deck",
    description=(
        "AI/RAG backend for the ASTRID Mission Copilot. "
        "Provides grounded, documentation-backed responses to spacecraft "
        "system questions and emergency procedures."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────────
# Origins are configured via CORS_ORIGINS in .env so this works
# identically in local dev and any hosted environment.

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────────────────────────

app.include_router(router)


# ── Startup log ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def on_startup() -> None:
    mode = "MOCK" if settings.mock_mode else "LIVE"
    logger.info("ASTRID backend starting — mode=%s", mode)
    if settings.mock_mode:
        logger.info(
            "MOCK_MODE=true: IBM services are bypassed. "
            "Set MOCK_MODE=false in .env once credentials are ready."
        )
    else:
        has_creds = settings.has_watsonx_credentials
        logger.info("watsonx credentials present: %s", has_creds)
        if not has_creds:
            logger.warning(
                "MOCK_MODE=false but WATSONX_API_KEY or WATSONX_PROJECT_ID is missing. "
                "Requests to /api/v1/query will return 503 until credentials are set."
            )
