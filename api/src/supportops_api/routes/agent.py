"""POST /v1/agent: answer with tools (search, look up a ticket, create a ticket).

Exists only when AGENT_ENABLED=true (main.py). Without it: 404.

    Idempotency-Key header (a UUID the client makes once per user action)
        sent     -> an HTTP retry with the same key can't create a second ticket
        not sent -> we make one: protects within this request, not across retries
"""

import time
import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Header, Request
from pydantic import BaseModel

from supportops_api.agent.loop import Limits, run_agent
from supportops_api.agent.tickets import TicketStore
from supportops_api.agent.tools import ToolContext
from supportops_api.answer import Citation
from supportops_api.ledger import (
    Ledger,
    RequestRecord,
    add_up_attempts,
    collect_calls,
    record_safely,
)
from supportops_api.llm.types import ToolLLMClient
from supportops_api.routes.ask import AskRequest, Usage, get_ledger, get_llm_client

router = APIRouter(prefix="/v1", tags=["agent"])


class StepOut(BaseModel):
    iteration: int
    tool: str
    status: str
    latency_ms: int


class AgentResponse(BaseModel):
    answer: str
    stop_reason: str
    needs_escalation: bool
    citations: list[Citation]
    ticket_id: uuid.UUID | None  # show THIS in the UI, not an id from the text
    steps: list[StepOut]
    usage: Usage


def get_ticket_store(request: Request) -> TicketStore:
    return request.app.state.ticket_store


def get_agent_limits(request: Request) -> Limits:
    return request.app.state.agent_limits


@router.post("/agent", response_model=AgentResponse)
async def agent(
    request: AskRequest,
    llm: Annotated[ToolLLMClient, Depends(get_llm_client)],
    ledger: Annotated[Ledger, Depends(get_ledger)],
    tickets: Annotated[TicketStore, Depends(get_ticket_store)],
    limits: Annotated[Limits, Depends(get_agent_limits)],
    background: BackgroundTasks,
    # UUID, not any string: until auth exists everyone shares one key space, and
    # two customers both sending "1" would get each other's ticket.
    idempotency_key: Annotated[uuid.UUID | None, Header()] = None,
) -> AgentResponse:
    started_at = time.perf_counter()
    run_id = uuid.uuid4()
    tenant_id = None  # ADR-0002: comes from the auth dependency later
    ctx = ToolContext(
        tenant_id=tenant_id,
        idempotency_key=str(idempotency_key or run_id),
        tickets=tickets,
    )
    with collect_calls() as attempts:
        result = await run_agent(
            llm, request.question, ctx, run_id=run_id, limits=limits
        )

    totals = add_up_attempts(attempts)
    background.add_task(
        record_safely,
        ledger,
        RequestRecord(
            id=run_id,
            tenant_id=tenant_id,
            endpoint="agent",
            outcome=result.stop_reason,
            latency_ms=round((time.perf_counter() - started_at) * 1000),
        ),
        attempts,
    )
    return AgentResponse(
        answer=result.answer,
        stop_reason=result.stop_reason,
        needs_escalation=result.needs_escalation,
        citations=[Citation(source_id=c.id, snippet=c.text) for c in result.citations],
        ticket_id=result.ticket_id,
        # vars(step) = the dataclass's fields as a dict.
        steps=[StepOut(**vars(step)) for step in result.steps],
        usage=Usage(**vars(totals)),
    )
