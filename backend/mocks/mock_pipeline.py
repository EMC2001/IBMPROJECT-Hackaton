"""
Mock pipeline — returns a hardcoded fixture ASTRIDResponse.

Used when MOCK_MODE=true in config. This allows all teammates to integrate
against the real API contract before IBM credentials or PDFs are available.

To toggle: set MOCK_MODE=true in .env (it is true by default for new installs).
"""

import uuid
from backend.api.schemas import ASTRIDResponse, ProcedureStep, SourceCitation


MOCK_RESPONSE_TEMPLATE = ASTRIDResponse(
    diagnosis=(
        "Possible O2 partial pressure drop in Module 2 — consistent with "
        "slow leak or sensor drift. Immediate crew action required."
    ),
    severity="HIGH",
    summary=(
        "The ISS Emergency Procedures manual specifies a 3-step immediate "
        "response for cabin O2 pressure loss above 2%. Crew should don "
        "oxygen masks and contact Mission Control."
    ),
    procedure=[
        ProcedureStep(
            step=1,
            instruction=(
                "Don portable oxygen mask immediately if cabin O2 "
                "partial pressure drops below 19.5 kPa (146 mmHg)."
            ),
        ),
        ProcedureStep(
            step=2,
            instruction=(
                "Isolate Module 2 by closing and latching the Node 1 "
                "hatch. Confirm hatch seal indicator is green."
            ),
        ),
        ProcedureStep(
            step=3,
            instruction=(
                "Contact Mission Control via CAPCOM on channel 1 and "
                "report module, current O2 reading, and hatch status."
            ),
        ),
    ],
    warnings=[
        "Do not attempt manual valve adjustment without explicit Mission Control authorization.",
        "If O2 drops below 16%, initiate emergency crew evacuation to the Soyuz vehicle.",
    ],
    sources=[
        SourceCitation(
            document="ISS Crew Safety Handbook",
            section="Section 4.2 — Cabin Atmosphere Loss",
            page=47,
            relevance_score=0.91,
        ),
        SourceCitation(
            document="NASA-STD-3001 Vol. 1 — Crew Health",
            section="Section 6.3 — Atmospheric Composition Requirements",
            page=112,
            relevance_score=0.78,
        ),
    ],
    confidence="high",
    needs_clarification=False,
    conversation_id="mock-conversation-id",
)


def get_mock_response(conversation_id: str | None = None) -> ASTRIDResponse:
    """Return the fixture response with the provided or a new conversation_id."""
    response = MOCK_RESPONSE_TEMPLATE.model_copy(deep=True)
    response.conversation_id = conversation_id or str(uuid.uuid4())
    return response
