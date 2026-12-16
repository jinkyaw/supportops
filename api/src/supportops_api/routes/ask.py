"""POST /v1/ask: answer a support question.

Flow: JSON body -> pydantic validates against AskRequest (invalid -> 422, this
code never runs) -> ask() awaits the LLM client (retries happen inside it)
-> AskResponse validated -> JSON to client. If the LLM still fails after
retries, the route returns an honest fallback instead of a 500.
pydantic is the Python equivalent of zod: classes describe the data's shape.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from supportops_api.llm.errors import LLMError
from supportops_api.llm.types import LLMClient

logger = logging.getLogger(__name__)

# prefix: every route here starts with /v1, so "/ask" -> /v1/ask.
# Versioning lets a breaking change ship as /v2 while old clients keep /v1
# (Stripe and OpenAI do the same). tags only group endpoints in /docs.
router = APIRouter(prefix="/v1", tags=["ask"])

# Reusable constrained type: a string with rules attached.
# strip_whitespace: "  hi  " -> "hi". min_length=1: rejects empty or spaces-only.
# max_length=2000 (~500 tokens): every character becomes prompt tokens, which
# cost money and add latency; the cap is the first cost and abuse control
# (no 5 MB bodies, less room to hide prompt injection).
Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]

# Kept short and fixed. Retrieval and the citation schema arrive Wed 16 Dec
# and in week 3; until then the model answers from general knowledge only.
SYSTEM_PROMPT = (
    "You are a customer-support assistant. Answer briefly and politely. "
    "If you are not sure, say so and suggest contacting a human agent."
)
# Caps output tokens: bounds cost and latency per request.
MAX_ANSWER_TOKENS = 512


class AskRequest(BaseModel):
    """Request contract: exactly {"question": "..."}."""

    # Reject unknown fields with 422 instead of silently ignoring them, e.g. a
    # client-sent tenant_id (ADR-0002). Tenant identity comes from the verified
    # auth token, never from the body or a plain header.
    model_config = ConfigDict(extra="forbid")

    question: Question


class Citation(BaseModel):
    """Where an answer came from: which document and the quoted text.

    Placeholder shape; finalised with the answer schema on Wed 16 Dec.
    """

    source_id: str
    snippet: str


class AskResponse(BaseModel):
    """Response contract for every answer."""

    answer: str
    # Every answer cites its sources: users can verify it, and evals can
    # measure hallucination later.
    citations: list[Citation]
    # ge/le = greater-or-equal / less-or-equal: must be in [0, 1]. If our code
    # produced 1.5, pydantic raises instead of sending nonsense.
    confidence: float = Field(ge=0.0, le=1.0)
    # Hand off to a human: the LLM recommends, people handle the exceptions.
    needs_escalation: bool


def get_llm_client(request: Request) -> LLMClient:
    """Dependency: hand the route the shared client built in create_app.

    Routes never construct clients themselves, so tests swap in a fake by
    passing it to create_app.
    """
    return request.app.state.llm_client


# On POST /v1/ask call this function. response_model: validate the output and
# document it. `request: AskRequest` makes FastAPI parse and validate the JSON
# body. `Depends(get_llm_client)` makes FastAPI call get_llm_client and pass
# the result in (dependency injection).
# async def: it awaits the LLM call (1-30 s), so the worker serves other
# requests while waiting. Everything inside must be non-blocking.
@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest, llm: Annotated[LLMClient, Depends(get_llm_client)]
) -> AskResponse:
    try:
        result = await llm.complete(
            system=SYSTEM_PROMPT, prompt=request.question, max_tokens=MAX_ANSWER_TOKENS
        )
    except LLMError as exc:
        # Retries already happened inside the client. Degrade honestly instead
        # of returning a 500: no answer, zero confidence, hand off to a human.
        # Log the error type only; never the question text (may contain PII).
        logger.warning("llm_call_failed error_type=%s", type(exc).__name__)
        return AskResponse(
            answer="Sorry, I can't answer right now. A support agent will follow up.",
            citations=[],
            confidence=0.0,
            needs_escalation=True,
        )

    # No retrieval yet, so the answer is ungrounded: no citations, and it's
    # flagged for escalation. Wednesday's schema has the model return its own
    # confidence and escalation flag, validated by pydantic.
    return AskResponse(
        answer=result.text,
        citations=[],
        confidence=0.0,
        needs_escalation=True,
    )
