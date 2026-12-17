"""POST /v1/ask: answer a support question.

Flow: JSON body -> pydantic validates against AskRequest (invalid -> 422, this
code never runs) -> retrieve() chunks -> answer_question() (answer.py: LLM
call with retries inside the client, JSON validated, one repair, fallback)
-> AskResponse validated -> JSON to client. If the LLM still fails after
retries, the route returns an honest fallback instead of a 500.
pydantic is the Python equivalent of zod: classes describe the data's shape.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, StringConstraints

from supportops_api.answer import AskResponse, answer_question, fallback_response
from supportops_api.llm.errors import LLMError
from supportops_api.llm.types import LLMClient
from supportops_api.retrieval import retrieve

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


class AskRequest(BaseModel):
    """Request contract: exactly {"question": "..."}."""

    # Reject unknown fields with 422 instead of silently ignoring them, e.g. a
    # client-sent tenant_id (ADR-0002). Tenant identity comes from the verified
    # auth token, never from the body or a plain header.
    model_config = ConfigDict(extra="forbid")

    question: Question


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
    # The route only wires things together; the logic lives in answer.py
    # (testable without HTTP). Validation failures are handled inside
    # answer_question; only provider failures (LLMError) come out of it.
    chunks = retrieve(request.question)
    try:
        return await answer_question(llm, request.question, chunks)
    except LLMError as exc:
        # Retries already happened inside the client. Degrade honestly instead
        # of returning a 500. Log the error type only; never the question text
        # (may contain PII).
        logger.warning("llm_call_failed error_type=%s", type(exc).__name__)
        return fallback_response()
