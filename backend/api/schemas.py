"""
Pydantic request/response schemas for the ASTRID API.

These models define the contract between the AI/RAG backend and all teammates:
  - Frontend teammate  → sends QueryRequest, receives ASTRIDResponse
  - Voice teammate     → same as frontend (plain text message)
  - Mission Systems    → sends TelemetryRequest, receives ASTRIDResponse
  - Frontend           → sends FeedbackRequest after user rates a response

⚠️  PENDING: ASTRIDResponse schema must be approved by the frontend teammate
    before Phase 1 is marked complete. Share this file for review.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


# ── Sub-models ──────────────────────────────────────────────────────────────────

class ProcedureStep(BaseModel):
    """A single numbered step in a procedure."""

    step: int = Field(description="Step number, starting at 1")
    instruction: str = Field(description="Plain-language instruction for this step")


class SourceCitation(BaseModel):
    """A traceable reference to a source document chunk.

    NOTE: These values always come from retrieval metadata, never from model
    generation. This is the primary anti-hallucination citation guard.
    """

    document: str = Field(description="Document title")
    section: str | None = Field(
        default=None,
        description="Section heading if detected during ingestion",
    )
    page: int | None = Field(
        default=None,
        description="Page number within the source document",
    )
    relevance_score: float = Field(
        description="Cosine similarity score from retrieval (0.0–1.0)"
    )


# ── Primary response model ───────────────────────────────────────────────────────

class ASTRIDResponse(BaseModel):
    """Structured ASTRID response returned by POST /api/v1/query.

    The frontend renders this directly. All fields must be agreed with the
    frontend teammate before implementing any UI against this schema.
    """

    diagnosis: str | None = Field(
        default=None,
        description="ASTRID's assessment of the situation based on retrieved docs",
    )
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL", "UNKNOWN"] = Field(
        description="Severity level derived from documentation"
    )
    summary: str = Field(
        description="One or two sentence summary of the response or inability to respond"
    )
    procedure: list[ProcedureStep] = Field(
        default_factory=list,
        description="Step-by-step procedure from retrieved documentation. Empty if none found.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Safety warnings extracted from documentation",
    )
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description=(
            "Source citations derived from retrieval metadata. "
            "Always overridden by the backend — never from model output."
        ),
    )
    confidence: Literal["high", "medium", "insufficient"] = Field(
        description=(
            "high=directly from docs, medium=interpretation, "
            "insufficient=not enough documentation found"
        )
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when ASTRID needs more information to answer reliably",
    )
    conversation_id: str = Field(
        description="UUID for this conversation thread. Generated server-side if not supplied."
    )


# ── Request models ───────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request body for POST /api/v1/query.

    Compatible with both text and voice (transcribed) input.
    """

    message: str = Field(
        description="The user's question or situation description in natural language",
        min_length=1,
        max_length=2000,
    )
    conversation_id: str | None = Field(
        default=None,
        description=(
            "Optional UUID to continue an existing conversation. "
            "A new ID is generated and returned if not supplied."
        ),
    )


class TelemetryRequest(BaseModel):
    """Request body for POST /api/v1/telemetry (stub — Phase 10).

    Mission Systems teammate sends current spacecraft readings.
    These are converted to a natural-language query and passed through
    the same RAG pipeline as a QueryRequest.
    """

    module: str | None = Field(default=None, description="Spacecraft module name")
    oxygen_pressure: float | None = Field(
        default=None, description="O2 pressure as percentage of nominal"
    )
    co2: float | None = Field(
        default=None, description="CO2 concentration in mmHg or %"
    )
    temperature: float | None = Field(
        default=None, description="Cabin temperature in Celsius"
    )
    conversation_id: str | None = Field(default=None)


class FeedbackRequest(BaseModel):
    """Request body for POST /api/v1/feedback.

    Frontend sends this after the user rates an ASTRID response.
    """

    conversation_id: str = Field(description="ID of the conversation being rated")
    rating: Literal["accurate", "inaccurate"] = Field(
        description="User's accuracy rating"
    )
    reason: (
        Literal[
            "incorrect_procedure",
            "incorrect_diagnosis",
            "missing_information",
            "missing_warning",
            "incorrect_citation",
            "other",
        ]
        | None
    ) = Field(default=None, description="Optional reason for an inaccurate rating")


# ── Utility response models ───────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    vector_store: str
    llm: str
    mock_mode: bool


class FeedbackResponse(BaseModel):
    status: str
