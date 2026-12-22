"""Cost ledger: every LLM attempt is recorded, including retries and failures.

The app is built the way production builds it (Retrying -> Recording -> adapter),
with a scripted fake adapter at the bottom and an in-memory ledger.

Run:  uv run pytest tests/test_ledger.py -q
"""

import asyncio
import json
import logging
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from supportops_api import ledger as ledger_module
from supportops_api.ledger import RecordingLLMClient, collect_calls
from supportops_api.llm.errors import LLMServerError
from supportops_api.llm.retry import RetryingLLMClient
from supportops_api.main import create_app
from tests.fakes import InMemoryLedger, ScriptedAdapter, model_json

QUESTION = {"question": "How do refunds work?"}


async def no_sleep(_seconds: float) -> None:
    """Retry backoff without the wait."""


def build(
    script: list,
    *,
    model: str = "fake-model",
    total_timeout_s: float = 30.0,
    ledger: InMemoryLedger | None = None,
) -> tuple[TestClient, InMemoryLedger]:
    mem = ledger or InMemoryLedger()
    llm = RetryingLLMClient(
        RecordingLLMClient(ScriptedAdapter(script, model=model), model=model),
        max_attempts=3,
        total_timeout_s=total_timeout_s,
        sleep=no_sleep,
    )
    return TestClient(create_app(llm_client=llm, ledger=mem)), mem


@pytest.fixture(autouse=True)
def fresh_price_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    # The warn-once memory is per process; give every test a clean one.
    monkeypatch.setattr(ledger_module, "_warned_models", set())


def test_happy_path_one_request_one_priced_attempt() -> None:
    client, mem = build([model_json()], model="claude-haiku-5-5")

    assert client.post("/v1/ask", json=QUESTION).status_code == 200

    [request] = mem.requests
    assert (request.endpoint, request.outcome) == ("ask", "answered")
    [[call]] = mem.calls
    assert (call.attempt, call.status, call.input_tokens, call.output_tokens) == (
        1,
        "ok",
        1000,
        200,
    )
    # 1000 x $0.10/1M + 200 x $0.50/1M = 0.0001 + 0.0001
    assert call.cost_usd == Decimal("0.0002")


def test_q1_repair_call_crashes_every_attempt_is_a_row() -> None:
    """Monday's closeout Q1. Call 1 returns bad JSON; the repair call fails 3
    times (retries). Before the ledger, only call 1 was counted."""
    boom = LLMServerError("503")
    client, mem = build(["not json", boom, boom, boom], model="claude-haiku-5-5")

    body = client.post("/v1/ask", json=QUESTION).json()

    # What the USER sees: the honest fallback, not a 500.
    assert body["needs_escalation"] is True
    # What the LEDGER says: 4 attempts, 3 of them failed with unknown cost.
    assert mem.requests[0].outcome == "fallback_llm_error"
    rows = mem.calls[0]
    assert [(r.attempt, r.status) for r in rows] == [
        (1, "ok"),
        (2, "server_error"),
        (3, "server_error"),
        (4, "server_error"),
    ]
    assert rows[0].cost_usd == Decimal("0.0002")
    assert all(r.input_tokens is None and r.cost_usd is None for r in rows[1:])


def test_repair_also_invalid_is_its_own_outcome() -> None:
    client, mem = build(["not json", "still not json"])
    client.post("/v1/ask", json=QUESTION)
    assert mem.requests[0].outcome == "fallback_invalid_output"
    assert [r.status for r in mem.calls[0]] == [
        "ok",
        "ok",
    ]  # billed twice, both "worked"


def test_total_budget_timeout_records_unknown_cost_not_zero() -> None:
    """The model may still be generating when we give up: cost is NULL, never 0."""
    client, mem = build(["HANG"], total_timeout_s=0.05)

    assert client.post("/v1/ask", json=QUESTION).json()["needs_escalation"] is True

    [[call]] = mem.calls
    assert call.status == "cancelled"
    assert call.input_tokens is None and call.cost_usd is None
    assert mem.requests[0].outcome == "fallback_llm_error"


def test_missing_price_warns_once_per_model(caplog: pytest.LogCaptureFixture) -> None:
    client, mem = build([model_json()], model="brand-new-model")

    with caplog.at_level(logging.WARNING):
        client.post("/v1/ask", json=QUESTION)
        client.post("/v1/ask", json=QUESTION)

    warnings = [r for r in caplog.records if "model_price_missing" in r.getMessage()]
    assert len(warnings) == 1
    assert "model=brand-new-model" in warnings[0].getMessage()
    # Tokens are still recorded; only the cost is unknown.
    assert mem.calls[1][0].input_tokens == 1000 and mem.calls[1][0].cost_usd is None


def test_ledger_failure_never_breaks_the_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _ = build(
        [model_json()], ledger=InMemoryLedger(fail_with=ConnectionError("db down"))
    )

    with caplog.at_level(logging.WARNING):
        response = client.post("/v1/ask", json=QUESTION)

    assert response.status_code == 200 and response.json()["needs_escalation"] is False
    assert any(
        "ledger_write_failed error_type=ConnectionError" in r.getMessage()
        for r in caplog.records
    )


class SlowLedger(InMemoryLedger):
    """A database that is slow (or down and waiting on its timeout)."""

    def __init__(self, events: list[str]):
        super().__init__()
        self.events = events

    async def record(self, request, calls) -> None:
        await asyncio.sleep(0.2)
        await super().record(request, calls)
        self.events.append("ledger_written")


async def test_slow_ledger_does_not_delay_the_ask_response() -> None:
    # Q3 "database down": the user must get the answer BEFORE the ledger write
    # finishes. TestClient waits for background work, so it can't see the
    # order; we drive the ASGI app by hand and log events as they happen.
    events: list[str] = []
    mem = SlowLedger(events)
    llm = RecordingLLMClient(ScriptedAdapter([model_json()]), model="fake-model")
    app = create_app(llm_client=llm, ledger=mem)
    body = json.dumps(QUESTION).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/ask",
        "raw_path": b"/v1/ask",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("test", 1),
        "server": ("test", 80),
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict) -> None:
        if message["type"] == "http.response.body" and not message.get("more_body"):
            events.append("response_sent")

    await app(scope, receive, send)

    assert events == ["response_sent", "ledger_written"]
    assert mem.requests[0].outcome == "answered"


def test_stream_records_usage_and_never_leaks_it_to_the_client() -> None:
    client, mem = build([model_json()], model="claude-haiku-5-5")

    with client.stream("POST", "/v1/ask/stream", json=QUESTION) as response:
        body = response.read().decode()

    [request] = mem.requests
    assert (request.endpoint, request.outcome) == ("ask_stream", "answered")
    [[call]] = mem.calls
    assert (call.status, call.input_tokens, call.output_tokens) == ("ok", 500, 40)
    # 500 x $0.10/1M + 40 x $0.50/1M = 0.00005 + 0.00002
    assert call.cost_usd == Decimal("0.00007")
    # The usage object is consumed by the recording layer, not streamed as text.
    assert "StreamUsage" not in body


async def test_stream_closed_early_has_unknown_tokens() -> None:
    """No final usage item arrives when the client disconnects: NULL, not 0."""
    llm = RecordingLLMClient(ScriptedAdapter([model_json()]), model="fake-model")
    with collect_calls() as attempts:
        deltas = llm.stream(system="s", prompt="p", max_tokens=10)
        await anext(deltas)  # read one delta...
        await deltas.aclose()  # ...then the "client" goes away

    [call] = attempts
    assert call.status == "cancelled"
    assert call.input_tokens is None and call.cost_usd is None
