"""
FastAPI route definitions for the ASTRID API.

All endpoints are versioned under /api/v1/.

Current endpoints:
  POST  /api/v1/query     — main RAG query (mock or real depending on MOCK_MODE)
  POST  /api/v1/telemetry — spacecraft vitals → RAG query (stub, Phase 10)
  POST  /api/v1/feedback  — store user accuracy rating
  GET   /api/v1/health    — service health check
"""

import uuid
import logging

from fastapi import APIRouter, HTTPException

from backend.config import settings
from backend.api.schemas import (
    ASTRIDResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    QueryRequest,
    TelemetryRequest,
)
from backend.mocks.mock_pipeline import get_mock_response

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")


# ── Query ────────────────────────────────────────────────────────────────────────

@router.post("/query", response_model=ASTRIDResponse)
async def query(request: QueryRequest) -> ASTRIDResponse:
    """Main ASTRID query endpoint.

    Accepts a natural-language message and an optional conversation_id.
    Returns a structured ASTRID response grounded in NASA/ISS documentation.

    In MOCK_MODE=true, returns a fixture response without calling IBM services.
    Compatible with both text and transcribed voice input.
    """
    logger.info(
        "Query received | mock=%s | conversation_id=%s | message=%.80s...",
        settings.mock_mode,
        request.conversation_id,
        request.message,
    )

    if settings.mock_mode:
        return get_mock_response(conversation_id=request.conversation_id)

    # Real pipeline — wired in Phase 8
    # from backend.rag.pipeline import run_query
    # return await run_query(request.message, request.conversation_id)
    raise HTTPException(
        status_code=503,
        detail=(
            "MOCK_MODE is disabled but the real RAG pipeline is not yet wired. "
            "Set MOCK_MODE=true in .env to use the fixture response, "
            "or wait for Phase 8 implementation."
        ),
    )


# ── Telemetry (stub) ─────────────────────────────────────────────────────────────

@router.post("/telemetry", response_model=ASTRIDResponse)
async def telemetry(request: TelemetryRequest) -> ASTRIDResponse:
    """Spacecraft telemetry endpoint (stub — implemented in Phase 10).

    Mission Systems teammate sends current spacecraft readings.
    These are converted to a natural-language query and passed through
    the same RAG pipeline as a QueryRequest.
    """
    # Build a natural-language summary of the telemetry readings
    parts: list[str] = []
    if request.module:
        parts.append(f"module {request.module}")
    if request.oxygen_pressure is not None:
        parts.append(f"O2={request.oxygen_pressure}%")
    if request.co2 is not None:
        parts.append(f"CO2={request.co2}")
    if request.temperature is not None:
        parts.append(f"temp={request.temperature}°C")

    message = (
        f"Current spacecraft readings: {', '.join(parts)}. "
        "Are any of these readings abnormal? What is the recommended procedure?"
        if parts
        else "No telemetry values provided. Is the spacecraft nominal?"
    )

    synthetic_request = QueryRequest(
        message=message,
        conversation_id=request.conversation_id,
    )
    return await query(synthetic_request)


# ── Feedback ─────────────────────────────────────────────────────────────────────

@router.post("/feedback", response_model=FeedbackResponse)
async def feedback(request: FeedbackRequest) -> FeedbackResponse:
    """Store a user accuracy rating for an ASTRID response.

    Called by the frontend after the user rates a response as accurate/inaccurate.
    Feedback is stored to SQLite in Phase 9.
    """
    logger.info(
        "Feedback received | conversation_id=%s | rating=%s | reason=%s",
        request.conversation_id,
        request.rating,
        request.reason,
    )

    if not settings.mock_mode:
        # Real store wired in Phase 9
        # from backend.evaluation.feedback_store import record_feedback
        # await record_feedback(request.conversation_id, request.rating, request.reason)
        pass

    return FeedbackResponse(status="recorded")


# ── Health ────────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Service health check.

    Returns connection status for the vector store and LLM,
    plus whether mock mode is active.
    """
    return HealthResponse(
        status="ok",
        vector_store="mock" if settings.mock_mode else "unknown",
        llm="mock" if settings.mock_mode else "unknown",
        mock_mode=settings.mock_mode,
    )
