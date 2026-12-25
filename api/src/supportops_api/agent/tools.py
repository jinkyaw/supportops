"""The agent's tools, and execute(): the only place where a tool actually runs.

    ToolCall (from the model) ──► execute()
                                    ├─ tool exists?         no ─► "error: unknown tool"
                                    ├─ arguments valid?     no ─► "error: invalid arguments ..."
                                    ├─ run, max 5 s   timeout ─► "error: timed out ..."
                                    │                   crash ─► "error: tool failed"
                                    └─ ok ─► result text
                                                  │
                    ALWAYS a ToolOutcome, never an exception: the model reads
                    the error and can fix its arguments or try something else.

Trust: arguments come from a model that read user text, so treat them like a
form submitted by a stranger. tenant_id and the idempotency key come from OUR
context, never from the arguments.
"""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from supportops_api.agent.tickets import TicketStore
from supportops_api.llm.types import ToolCall, ToolSpec
from supportops_api.retrieval import Chunk, retrieve

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolContext:
    """What tools need but the model must not control."""

    tenant_id: str | None
    idempotency_key: str
    tickets: TicketStore


@dataclass(frozen=True)
class ToolOutput:
    content: str  # the text the model reads
    chunks: tuple[Chunk, ...] = ()  # sources shown, to verify citations later
    ticket_id: uuid.UUID | None = None  # set only if a ticket really exists


@dataclass(frozen=True)
class ToolOutcome:
    # ok | unknown_tool | invalid_arguments | timeout | error
    status: str
    output: ToolOutput
    latency_ms: int


# --- Arguments: one pydantic model per tool -------------------------------------
# The same class gives the model its JSON Schema AND validates what comes back,
# so the two can't drift apart.
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchKbArgs(_Args):
    query: str = Field(min_length=1, max_length=300, description="Search keywords")


class GetTicketArgs(_Args):
    ticket_id: uuid.UUID = Field(description="The ticket id the customer gave")


class CreateTicketArgs(_Args):
    subject: str = Field(min_length=1, max_length=120, description="Short summary")
    description: str = Field(
        min_length=1, max_length=2000, description="The problem, in the user's words"
    )


# --- Tool bodies ------------------------------------------------------------------
def _words(text: str) -> set[str]:
    # Words of 3+ letters; a final "s" is dropped so "refunds" matches "refund".
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


async def search_kb(args: SearchKbArgs, _ctx: ToolContext) -> ToolOutput:
    """Keyword stub: rank by shared words. Hybrid search replaces it next week."""
    wanted = _words(args.query)
    scored = [(len(wanted & _words(c.text)), c) for c in retrieve(args.query)]
    # sorted is stable, so equal scores keep their original order.
    ranked = sorted(scored, key=lambda pair: pair[0], reverse=True)
    hits = tuple(chunk for score, chunk in ranked if score > 0)[:3]
    if not hits:
        return ToolOutput("No matching articles.")
    return ToolOutput("\n".join(f"[{c.id}] {c.text}" for c in hits), chunks=hits)


async def get_ticket(args: GetTicketArgs, ctx: ToolContext) -> ToolOutput:
    ticket = await ctx.tickets.get(tenant_id=ctx.tenant_id, ticket_id=args.ticket_id)
    if ticket is None:
        # Same words for "doesn't exist" and "belongs to another tenant", so
        # nobody can use this tool to find out which ids are real.
        return ToolOutput("No ticket with that id.")
    return ToolOutput(f"Ticket {ticket.id}: {ticket.subject} (status: {ticket.status})")


async def create_ticket(args: CreateTicketArgs, ctx: ToolContext) -> ToolOutput:
    ticket, created = await ctx.tickets.create(
        tenant_id=ctx.tenant_id,
        key=ctx.idempotency_key,
        subject=args.subject,
        description=args.description,
    )
    if created:
        return ToolOutput(f"Created ticket {ticket.id}.", ticket_id=ticket.id)
    return ToolOutput(
        f"This request already has ticket {ticket.id}: {ticket.subject}. "
        "No new ticket was created.",
        ticket_id=ticket.id,
    )


# --- Registry -----------------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    name: str
    description: str  # the model picks tools by reading this: it's a prompt
    args: type[_Args]
    run: Callable[[Any, ToolContext], Awaitable[ToolOutput]]
    # What the model should do after a timeout, when we can't know if it ran.
    on_timeout: str = "You may try once more."

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.args.model_json_schema())


TOOLS: tuple[Tool, ...] = (
    Tool(
        "search_kb",
        "Search the help centre. Use it before answering any policy or how-to question.",
        SearchKbArgs,
        search_kb,
    ),
    Tool(
        "get_ticket",
        "Look up one existing support ticket's status by its id.",
        GetTicketArgs,
        get_ticket,
    ),
    Tool(
        "create_ticket",
        "Create a support ticket for a human agent. Use it only when the customer asks "
        "for a human, or the help centre can't solve the problem. One per request.",
        CreateTicketArgs,
        create_ticket,
        on_timeout="The ticket may or may not exist. Calling again is safe: "
        "it can't create a duplicate.",
    ),
)


# --- execute(): the effectful half of the agent ---------------------------------------
async def execute(
    call: ToolCall,
    ctx: ToolContext,
    *,
    timeout_s: float,
    tools: tuple[Tool, ...] = TOOLS,
) -> ToolOutcome:
    started = time.perf_counter()

    def outcome(status: str, output: ToolOutput) -> ToolOutcome:
        ms = round((time.perf_counter() - started) * 1000)
        return ToolOutcome(status, output, ms)

    tool = next((t for t in tools if t.name == call.name), None)
    if tool is None:
        names = ", ".join(t.name for t in tools)
        return outcome(
            "unknown_tool", ToolOutput(f"error: unknown tool. Available: {names}")
        )
    try:
        args = tool.args.model_validate_json(call.arguments)
    except ValidationError as exc:
        # Field + reason, so the model can correct itself.
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
            for e in exc.errors()
        )
        return outcome(
            "invalid_arguments", ToolOutput(f"error: invalid arguments: {problems}")
        )
    try:
        async with asyncio.timeout(timeout_s):
            return outcome("ok", await tool.run(args, ctx))
    except TimeoutError:
        return outcome("timeout", ToolOutput(f"error: timed out. {tool.on_timeout}"))
    except Exception as exc:  # noqa: BLE001 - one broken tool must not end the run
        # Type only, to the log and not to the model: messages can hold SQL,
        # hostnames or personal data. (Cancellation isn't an Exception: it passes.)
        logger.warning(
            "agent_tool_failed tool=%s error_type=%s", tool.name, type(exc).__name__
        )
        return outcome("error", ToolOutput("error: the tool failed."))
