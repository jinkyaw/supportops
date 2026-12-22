"""POST /v1/ask: answer a support question.

Flow: JSON body -> pydantic validates against AskRequest (invalid -> 422, this
code never runs) -> retrieve() chunks -> answer_question() (answer.py: LLM
call with retries inside the client, JSON validated, one repair, fallback)
-> add up tokens and cost of every LLM call
-> AskResponseWithUsage validated -> JSON to client. If the LLM still fails after
retries, the route returns an honest fallback instead of a 500.
-> ledger: one `requests` row + one `llm_calls` row per attempt (ledger.py),
written after the answer is ready; a ledger failure never changes the response.
pydantic is the Python equivalent of zod: classes describe the data's shape.
"""

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Request

# Built-in SSE (FastAPI 0.135+): a route that `yield`s ServerSentEvent objects
# with response_class=EventSourceResponse streams them as text/event-stream.
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ConfigDict, StringConstraints

from supportops_api.answer import AskResponse, answer_question, fallback_response
from supportops_api.costs import add_up_calls
from supportops_api.ledger import Ledger, RequestRecord, collect_calls, record_safely
from supportops_api.llm.errors import LLMError
from supportops_api.llm.types import LLMClient, LLMResult
from supportops_api.prices import MODEL_PRICES
from supportops_api.retrieval import retrieve
from supportops_api.stream_answer import stream_answer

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


class Usage(BaseModel):
    """What this question used, across all of its LLM calls."""

    input_tokens: int
    output_tokens: int
    # Sent as a JSON string ("0.00036"), so no client rounds it through a float.
    # None = we have no price for the model that answered.
    cost_usd: Decimal | None
    llm_calls: int


class AskResponseWithUsage(AskResponse):
    """AskResponse plus usage. answer.py builds the answer; the route adds this."""

    usage: Usage


def get_llm_client(request: Request) -> LLMClient:
    """Dependency: hand the route the shared client built in create_app.

    Routes never construct clients themselves, so tests swap in a fake by
    passing it to create_app.
    """
    return request.app.state.llm_client


def get_ledger(request: Request) -> Ledger:
    """Dependency: the shared ledger (PostgresLedger, or NullLedger in tests)."""
    return request.app.state.ledger


def _ms_since(started_at: float) -> int:
    return round((time.perf_counter() - started_at) * 1000)


# On POST /v1/ask call this function. response_model: validate the output and
# document it. `request: AskRequest` makes FastAPI parse and validate the JSON
# body. `Depends(get_llm_client)` makes FastAPI call get_llm_client and pass
# the result in (dependency injection).
# async def: it awaits the LLM call (1-30 s), so the worker serves other
# requests while waiting. Everything inside must be non-blocking.
@router.post("/ask", response_model=AskResponseWithUsage)
async def ask(
    request: AskRequest,
    llm: Annotated[LLMClient, Depends(get_llm_client)],
    ledger: Annotated[Ledger, Depends(get_ledger)],
    # BackgroundTasks: FastAPI runs these AFTER the response has been sent.
    background: BackgroundTasks,
) -> AskResponseWithUsage:
    # The route only wires things together; the logic lives in answer.py
    # (testable without HTTP). Validation failures are handled inside
    # answer_question; only provider failures (LLMError) come out of it.
    started_at = time.perf_counter()
    chunks = retrieve(request.question)
    # The route owns this list and answer_question adds to it. If call 1 works
    # and call 2 raises LLMError, call 1 is still here, so we still count it.
    calls: list[LLMResult] = []
    # attempts: filled by RecordingLLMClient with EVERY attempt, retries and
    # failures included. `calls` above only has the ones that returned a result.
    with collect_calls() as attempts:
        try:
            answer = await answer_question(llm, request.question, chunks, calls)
            # The fallback is a constant, so equality tells us validation gave up.
            outcome = (
                "fallback_invalid_output"
                if answer == fallback_response()
                else "answered"
            )
        except LLMError as exc:
            # Retries already happened inside the client. Degrade honestly instead
            # of returning a 500. Log the error type only; never the question text
            # (may contain PII).
            logger.warning("llm_call_failed error_type=%s", type(exc).__name__)
            answer = fallback_response()
            outcome = "fallback_llm_error"

    totals = add_up_calls(calls, MODEL_PRICES)
    # One line per question: the record we search until the `requests` table
    # exists. Numbers and model names only, never the question or the answer.
    logger.info(
        "ask_finished models=%s input_tokens=%d output_tokens=%d cost_usd=%s "
        "llm_calls=%d latency_ms=%d",
        ",".join(c.model for c in calls) or "none",
        totals.input_tokens,
        totals.output_tokens,
        totals.cost_usd,
        totals.llm_calls,
        _ms_since(started_at),
    )
    # The ledger write runs after the user has the answer. If the database is
    # slow or down, record_safely waits up to 2 s and logs the failure, but
    # that time is no longer added to the user's response (Q3, 22 Dec).
    background.add_task(
        record_safely,
        ledger,
        RequestRecord(
            id=uuid.uuid4(),
            tenant_id=None,  # ADR-0002: comes from the auth dependency later
            endpoint="ask",
            outcome=outcome,
            latency_ms=_ms_since(started_at),
        ),
        attempts,
    )
    return AskResponseWithUsage(
        # dict(answer) = the answer's fields by name; ** passes each as an argument.
        **dict(answer),
        usage=Usage(
            input_tokens=totals.input_tokens,
            output_tokens=totals.output_tokens,
            cost_usd=totals.cost_usd,
            llm_calls=totals.llm_calls,
        ),
    )


# Streaming twin of /v1/ask: same request contract (AskRequest, so a client-sent
# tenant_id is still a 422), but the answer arrives as SSE events:
#   event: token  data: {"text": "..."}        (many)
#   event: done   data: {"citations": [...], "needs_escalation": ..., "citation_warning": ...}
#   event: error  data: {"message": "...", "needs_escalation": true}   (instead of done)
# POST, not GET: the browser's EventSource only does GET, but GET would put the
# question in the URL (logged by proxies = PII leak). The UI reads the stream
# with fetch() instead.
@router.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(
    request: AskRequest,
    llm: Annotated[LLMClient, Depends(get_llm_client)],
    ledger: Annotated[Ledger, Depends(get_ledger)],
) -> AsyncIterator[ServerSentEvent]:
    # Clock starts BEFORE retrieval: TTFT should include everything the user waits for.
    started_at = time.perf_counter()
    chunks = retrieve(request.question)
    # aclosing: when the client disconnects, FastAPI stops this generator, and
    # aclosing closes stream_answer -> retry wrapper -> adapter -> provider HTTP.
    # Outcome from the terminal event: done -> answered, error -> llm_error,
    # neither (we were closed mid-stream) -> client_disconnected.
    outcome = "client_disconnected"
    with collect_calls() as attempts:
        try:
            async with aclosing(
                stream_answer(llm, request.question, chunks, started_at=started_at)
            ) as events:
                async for ev in events:
                    if ev.event == "done":
                        outcome = "answered"
                    elif ev.event == "error":
                        outcome = "llm_error"
                    yield ServerSentEvent(event=ev.event, data=ev.data)
        finally:
            # finally: also runs when the client disconnects. record_safely
            # shields the write, so it completes even while we're cancelled.
            await record_safely(
                ledger,
                RequestRecord(
                    id=uuid.uuid4(),
                    tenant_id=None,
                    endpoint="ask_stream",
                    outcome=outcome,
                    latency_ms=_ms_since(started_at),
                ),
                attempts,
            )
