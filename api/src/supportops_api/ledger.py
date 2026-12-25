"""Cost ledger: one `requests` row per question, one `llm_calls` row per LLM attempt.

Why a ledger and not just a log line: the provider bills every ATTEMPT, including
retries and calls whose reply we threw away. To compare our totals with the
provider's invoice we need every attempt, its status, and its tokens.

Where each piece sits (the order the layers wrap each other in main.py):

    route ── collect_calls() ──────────────────────────────┐ (one list per request)
      │                                                    │
      ▼                                                    │
    RetryingLLMClient      retries happen HERE ...         │
      │                                                    │
      ▼                                                    │
    RecordingLLMClient     ... so this layer sees EVERY    │
      │                    attempt, and appends a          │
      ▼                    CallRecord to the list ─────────┘
    provider adapter (Claude / OpenAI-compatible)

    after the answer: route ── record_safely(ledger, RequestRecord, calls)
                                 └─► PostgresLedger: 1 transaction, 2 INSERTs

Rules the ledger follows:
- Unknown is NULL, never 0. A timeout's tokens and cost are unknown: the model
  may have finished generating after we stopped waiting, and we were billed.
- Cost is computed WHEN the call happens and stored. Prices change; a stored
  row must keep the price that applied that day.
- A ledger failure never fails the user's request (we log and move on). The
  existing `ask_finished` log line is the backup record.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Iterator
from contextlib import aclosing, contextmanager

# ContextVar = a variable whose value is per-request (per asyncio task), like
# AsyncLocalStorage in Node. OpenTelemetry carries the current trace the same way.
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol
from uuid import UUID

from psycopg_pool import AsyncConnectionPool

from supportops_api.costs import RequestUsage, calculate_cost
from supportops_api.llm.errors import (
    LLMClientError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from supportops_api.llm.types import (
    LLMClient,
    LLMResult,
    Message,
    StreamUsage,
    ToolSpec,
)
from supportops_api.prices import MODEL_PRICES

logger = logging.getLogger(__name__)


# --- Records (plain data, no DB code) ------------------------------------------
@dataclass(frozen=True)
class CallRecord:
    """One LLM attempt. Retries are separate rows, so 1 question can have 4."""

    attempt: int  # 1, 2, 3... in the order they happened within the request
    model: str
    # ok | timeout | rate_limited | server_error | client_error | cancelled
    # "ok" means the PROVIDER call worked; the reply may still fail our JSON
    # validation (that shows up as a second attempt).
    status: str
    input_tokens: int | None  # TOTAL input; None = unknown (failed or cut off)
    output_tokens: int | None
    # Parts of input_tokens (LLMResult explains the convention). None = unknown
    # or not reported by the provider.
    cached_input_tokens: int | None
    cache_write_input_tokens: int | None
    cost_usd: Decimal | None  # None = unknown tokens OR no price for the model
    latency_ms: int


@dataclass(frozen=True)
class RequestRecord:
    """One user question."""

    id: UUID
    # None until auth exists (ADR-0002); becomes NOT NULL with tenant isolation.
    tenant_id: str | None
    endpoint: str  # "ask" | "ask_stream" | "agent"
    # ask:        answered | fallback_invalid_output | fallback_llm_error
    # ask_stream: answered | llm_error | client_disconnected
    # agent:      answered | max_iterations | empty_reply | false_ticket_claim |
    #             llm_error | deadline
    outcome: str
    latency_ms: int


# --- Per-request collection ----------------------------------------------------
# default=None: a call made outside any request (a script, a test) isn't collected.
_current_calls: ContextVar[list[CallRecord] | None] = ContextVar(
    "ledger_calls", default=None
)


@contextmanager
def collect_calls() -> Iterator[list[CallRecord]]:
    """`with collect_calls() as calls:` every LLM attempt inside the block is
    appended to `calls`. Each request runs in its own asyncio task with its own
    copy of the context, so two concurrent requests never share a list."""
    calls: list[CallRecord] = []
    token = _current_calls.set(calls)
    try:
        yield calls
    finally:
        try:
            _current_calls.reset(token)
        except ValueError:
            # A streaming response can be closed from a different context than
            # the one that opened it; reset then refuses. The task is ending
            # anyway, so the value dies with it.
            pass


# --- Cost of one attempt -------------------------------------------------------
# Models we have already warned about, so the log says it once per process, not
# once per request (Ajinkya's idea, 21 Dec: make a missing price loud).
_warned_models: set[str] = set()


def call_cost(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_input_tokens: int | None = None,
    cache_write_input_tokens: int | None = None,
) -> Decimal | None:
    """Dollar cost of one attempt, or None if we can't know it."""
    if input_tokens is None or output_tokens is None:
        return None  # tokens unknown -> cost unknown (never guess 0)
    price = MODEL_PRICES.get(model)
    if price is None:
        if model not in _warned_models:
            _warned_models.add(model)
            # WARNING, not ERROR: the user's answer is fine, but every row for
            # this model will have cost_usd = NULL until prices.py is updated.
            logger.warning(
                "model_price_missing model=%s action=add_to_prices_py", model
            )
        return None
    return calculate_cost(
        input_tokens,
        output_tokens,
        price,
        cached_input_tokens=cached_input_tokens or 0,
        cache_write_input_tokens=cache_write_input_tokens or 0,
    )


def add_up_attempts(attempts: list[CallRecord]) -> RequestUsage:
    """Totals for one question. The response, the log line and the
    request_costs view all follow the same rule, so they can't disagree:
    tokens = what we know; cost = None if ANY attempt's cost is unknown."""
    # `x or 0`: None (unknown) adds nothing to the token totals.
    costs = [a.cost_usd for a in attempts]
    return RequestUsage(
        input_tokens=sum(a.input_tokens or 0 for a in attempts),
        output_tokens=sum(a.output_tokens or 0 for a in attempts),
        # sum(..., Decimal(0)): start from Decimal so an empty list is Decimal(0).
        cost_usd=None if None in costs else sum(costs, Decimal(0)),
        llm_calls=len(attempts),
    )


def _status_for(error: BaseException) -> str:
    # Order matters only for readability; these classes don't inherit from each other.
    if isinstance(error, LLMTimeoutError):
        return "timeout"
    if isinstance(error, LLMRateLimitError):
        return "rate_limited"
    if isinstance(error, LLMServerError):
        return "server_error"
    if isinstance(error, LLMClientError):
        return "client_error"
    # CancelledError: the retry layer's total budget ran out mid-call, or the
    # user disconnected. GeneratorExit: a stream was closed early.
    return "cancelled"


def _append(
    model: str,
    status: str,
    started: float,
    usage: LLMResult | StreamUsage | None = None,
) -> None:
    """Add one CallRecord to the current request's list (if there is one).
    usage=None: the attempt failed or was cut off, so every count is unknown."""
    calls = _current_calls.get()
    if calls is None:
        return  # not inside a request: nothing to collect into
    in_tok = usage.input_tokens if usage else None
    out_tok = usage.output_tokens if usage else None
    cached = usage.cached_input_tokens if usage else None
    written = usage.cache_write_input_tokens if usage else None
    calls.append(
        CallRecord(
            attempt=len(calls) + 1,
            model=model,
            status=status,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_input_tokens=cached,
            cache_write_input_tokens=written,
            cost_usd=call_cost(model, in_tok, out_tok, cached, written),
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
    )


# --- The recording layer ---------------------------------------------------------
class RecordingLLMClient:
    """Decorator around ONE provider adapter: records each call, changes nothing.

    It must sit BELOW RetryingLLMClient. Above it, it would see one call per
    question and miss every retry, which is exactly the hole in Monday's code.

    model: the configured model name, used for failed attempts (no response,
    so no provider-reported name). Successful attempts use result.model.
    """

    def __init__(self, inner: LLMClient, *, model: str) -> None:
        self._inner = inner
        self._model = model

    async def _recorded(self, call: Awaitable[LLMResult]) -> LLMResult:
        started = time.perf_counter()
        try:
            result = await call
        except (LLMError, asyncio.CancelledError) as exc:
            _append(self._model, _status_for(exc), started)
            raise  # recording never swallows an error or a cancellation
        _append(result.model, "ok", started, result)
        return result

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        return await self._recorded(
            self._inner.complete(system=system, prompt=prompt, max_tokens=max_tokens)
        )

    async def complete_with_tools(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int,
    ) -> LLMResult:
        # Every turn of the agent loop is an attempt too, so its cost is counted.
        return await self._recorded(
            self._inner.complete_with_tools(  # type: ignore[attr-defined]
                system=system, messages=messages, tools=tools, max_tokens=max_tokens
            )
        )

    async def stream(
        self, *, system: str, prompt: str, max_tokens: int
    ) -> AsyncIterator[str]:
        """Pass text up; keep the adapter's final StreamUsage for the ledger.

        adapter yields:  "Refunds" " are" ... StreamUsage(in=476, out=80)
        we yield:        "Refunds" " are" ...          (usage recorded, not passed up)
        """
        started = time.perf_counter()
        status = "ok"
        usage: StreamUsage | None = None  # stays None if the stream never finishes
        try:
            async with aclosing(
                self._inner.stream(system=system, prompt=prompt, max_tokens=max_tokens)
            ) as deltas:  # type: ignore[type-var]
                async for item in deltas:
                    if isinstance(item, StreamUsage):
                        usage = item
                    else:
                        yield item
        except (LLMError, asyncio.CancelledError, GeneratorExit) as exc:
            status = _status_for(exc)
            raise
        finally:
            # finally runs on success, error AND early close: one row per attempt.
            if usage is not None:
                _append(usage.model, status, started, usage)
            else:
                _append(self._model, status, started)


# --- Where records go --------------------------------------------------------------
class Ledger(Protocol):
    async def record(self, request: RequestRecord, calls: list[CallRecord]) -> None: ...


class NullLedger:
    """No database configured (e.g. the Render demo before Neon): drop records.
    main.py logs once at startup so this is never a silent surprise."""

    async def record(self, request: RequestRecord, calls: list[CallRecord]) -> None:
        return None


class PostgresLedger:
    """Writes one request and its attempts in ONE transaction: a request row
    without its calls (or calls without a request) can never exist."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def record(self, request: RequestRecord, calls: list[CallRecord]) -> None:
        # pool.connection(): borrow a connection, give it back at the end.
        async with self._pool.connection() as conn, conn.transaction():
            # %s placeholders: psycopg sends values separately from the SQL
            # (server-side parameters), so no value can ever become SQL injection.
            await conn.execute(
                "INSERT INTO requests (id, tenant_id, endpoint, outcome, latency_ms)"
                " VALUES (%s, %s, %s, %s, %s)",
                (
                    request.id,
                    request.tenant_id,
                    request.endpoint,
                    request.outcome,
                    request.latency_ms,
                ),
            )
            if calls:
                async with conn.cursor() as cur:
                    await cur.executemany(
                        "INSERT INTO llm_calls (request_id, attempt, model, status,"
                        " input_tokens, output_tokens, cached_input_tokens,"
                        " cache_write_input_tokens, cost_usd, latency_ms)"
                        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        [
                            (
                                request.id,
                                c.attempt,
                                c.model,
                                c.status,
                                c.input_tokens,
                                c.output_tokens,
                                c.cached_input_tokens,
                                c.cache_write_input_tokens,
                                c.cost_usd,
                                c.latency_ms,
                            )
                            for c in calls
                        ],
                    )


# Strong references to in-flight writes: asyncio keeps only weak references to
# tasks, so an unreferenced task can be garbage-collected mid-write.
_pending_writes: set[asyncio.Task[None]] = set()

# A slow database must not hold the user's response: cap the write.
LEDGER_WRITE_TIMEOUT_S = 2.0


async def record_safely(
    ledger: Ledger, request: RequestRecord, calls: list[CallRecord]
) -> None:
    """Write the records; on any failure log the error TYPE and carry on.

    The write runs in its own task behind asyncio.shield: if the request is
    cancelled while we wait (the user closed a stream), the write still finishes.
    """

    async def write() -> None:
        try:
            async with asyncio.timeout(LEDGER_WRITE_TIMEOUT_S):
                await ledger.record(request, calls)
        except Exception as exc:  # noqa: BLE001 - the ledger must never break a request
            # Type only: driver messages can include the SQL parameters.
            logger.warning(
                "ledger_write_failed error_type=%s request_id=%s",
                type(exc).__name__,
                request.id,
            )

    task = asyncio.create_task(write())
    _pending_writes.add(task)
    task.add_done_callback(_pending_writes.discard)
    await asyncio.shield(task)
