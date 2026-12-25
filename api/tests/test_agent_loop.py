"""The agent: decide() rules, execute() failures, and the loop that joins them."""

import asyncio
import json
import logging
import uuid

import pytest

from supportops_api.agent.loop import (
    Escalate,
    Finish,
    Limits,
    RunTools,
    claims_new_ticket,
    decide,
    run_agent,
)
from supportops_api.agent.tickets import InMemoryTicketStore
from supportops_api.agent.tools import (
    SearchKbArgs,
    Tool,
    ToolContext,
    ToolOutput,
    execute,
)
from supportops_api.llm.errors import LLMServerError
from supportops_api.llm.types import ToolCall
from tests.fakes import FakeToolLLM, text_turn, tool_turn

SEARCH = ("search_kb", {"query": "refund days"})
TICKET = ("create_ticket", {"subject": "Refund", "description": "Wants a human"})


def context(
    store: InMemoryTicketStore | None = None, *, key: str = "k1", tenant=None
) -> ToolContext:
    return ToolContext(tenant, key, store or InMemoryTicketStore())


async def run(llm: FakeToolLLM, ctx: ToolContext | None = None, **limits):
    return await run_agent(
        llm, "question", ctx or context(), run_id=uuid.uuid4(), limits=Limits(**limits)
    )


# --- decide(): pure, so no fakes and no async ----------------------------------------
def test_decide_text_finishes() -> None:
    assert decide(text_turn(" Hi "), iteration=1, max_iterations=5) == Finish("Hi")


def test_decide_tool_calls_run() -> None:
    reply = tool_turn(SEARCH, text="Let me check.")
    decision = decide(reply, iteration=4, max_iterations=5)
    assert decision == RunTools(reply.tool_calls)


def test_decide_last_turn_does_not_run_tools() -> None:
    decision = decide(tool_turn(TICKET), iteration=5, max_iterations=5)
    assert decision == Escalate("max_iterations")


def test_decide_empty_reply_escalates() -> None:
    decision = decide(text_turn("  "), iteration=1, max_iterations=5)
    assert decision == Escalate("empty_reply")


@pytest.mark.parametrize(
    ("text", "claim"),
    [
        ("I've created a ticket for you.", True),
        ("I\u2019ve just opened a new support ticket.", True),
        ("We have raised a ticket.", True),
        ("I created ticket 123.", True),
        ("A ticket has now been created.", True),
        ("Your ticket #123 has been submitted.", True),
        ("I can create a ticket if you like.", False),
        ("I haven't created a ticket.", False),
        ("I have not created a ticket.", False),
        ("No ticket has been created.", False),
        ("Your ticket is open.", False),
        ("You opened a ticket last week.", False),
        # Known gap: a handoff claim in other words is not caught.
        ("I've passed this to our team.", False),
    ],
)
def test_claims_new_ticket(text: str, claim: bool) -> None:
    assert claims_new_ticket(text) is claim


def test_decide_ticket_claim_needs_a_real_ticket() -> None:
    reply = text_turn("I've created a ticket.")
    lie = decide(reply, iteration=1, max_iterations=5, has_ticket=False)
    truth = decide(reply, iteration=2, max_iterations=5, has_ticket=True)
    assert lie == Escalate("false_ticket_claim")
    assert truth == Finish("I've created a ticket.")


# --- execute(): every failure is a result the model can read --------------------------
async def test_unknown_tool_lists_the_real_ones() -> None:
    result = await execute(ToolCall("1", "refund", "{}"), context(), timeout_s=1)
    assert result.status == "unknown_tool"
    assert "search_kb" in result.output.content


@pytest.mark.parametrize(
    "arguments",
    [
        "not json",
        "{}",
        '{"query": ""}',
        # The model must not be able to pick a tenant.
        '{"query": "x", "tenant_id": "acme"}',
    ],
)
async def test_bad_arguments_are_returned_not_raised(arguments: str) -> None:
    result = await execute(
        ToolCall("1", "search_kb", arguments), context(), timeout_s=1
    )
    assert result.status == "invalid_arguments"


def broken_tool(run) -> tuple[Tool, ...]:
    return (Tool("t", "test", SearchKbArgs, run),)


CALL_T = ToolCall("1", "t", '{"query": "x"}')


async def test_slow_tool_times_out() -> None:
    async def hang(_args, _ctx) -> ToolOutput:
        await asyncio.sleep(3600)
        return ToolOutput("never")

    result = await execute(CALL_T, context(), timeout_s=0.01, tools=broken_tool(hang))
    assert result.status == "timeout"


async def test_crash_details_stay_out_of_the_model_and_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def crash(_args, _ctx) -> ToolOutput:
        raise RuntimeError("password=hunter2")

    result = await execute(CALL_T, context(), timeout_s=1, tools=broken_tool(crash))
    assert result.status == "error"
    assert "hunter2" not in result.output.content + caplog.text


async def test_get_ticket_cannot_cross_tenants() -> None:
    store = InMemoryTicketStore()
    ticket, _ = await store.create(
        tenant_id="acme", key="k", subject="Secret", description="d"
    )
    call = ToolCall("1", "get_ticket", json.dumps({"ticket_id": str(ticket.id)}))

    own = await execute(call, context(store, tenant="acme"), timeout_s=1)
    other = await execute(call, context(store, tenant="globex"), timeout_s=1)

    assert "Secret" in own.output.content
    assert other.output.content == "No ticket with that id."


# --- The loop ---------------------------------------------------------------------------
async def test_search_then_answer_with_a_checked_citation() -> None:
    llm = FakeToolLLM(tool_turn(SEARCH), text_turn("30 days [demo_refund#1]."))
    result = await run(llm)

    assert (result.stop_reason, result.needs_escalation) == ("answered", False)
    assert [c.id for c in result.citations] == ["demo_refund#1"]
    assert [(s.iteration, s.tool, s.status) for s in result.steps] == [
        (1, "search_kb", "ok")
    ]
    # Turn 2 saw: the question, the model's own request, and our result.
    _question, asked, answered = llm.seen[1]
    assert asked.tool_calls[0].id == answered.call_id
    assert "within 30 days" in answered.content


async def test_citation_no_tool_returned_is_escalated() -> None:
    result = await run(FakeToolLLM(text_turn("Free forever [demo_fake#9].")))
    assert result.needs_escalation is True
    assert result.citations == ()


async def test_model_recovers_from_its_own_bad_arguments() -> None:
    llm = FakeToolLLM(
        tool_turn(("search_kb", "{oops")), tool_turn(SEARCH), text_turn("Done.")
    )
    result = await run(llm)
    assert [s.status for s in result.steps] == ["invalid_arguments", "ok"]
    assert result.stop_reason == "answered"


async def test_endless_tool_calls_stop_at_max_iterations() -> None:
    llm = FakeToolLLM(tool_turn(SEARCH))  # repeats forever
    result = await run(llm, max_iterations=3)

    assert result.stop_reason == "max_iterations"
    assert result.needs_escalation is True
    assert len(llm.seen) == 3  # model turns we paid for
    assert len(result.steps) == 2  # the last turn's tool was not run


async def test_total_deadline_stops_a_hanging_model() -> None:
    result = await run(FakeToolLLM("HANG"), total_timeout_s=0.01)
    assert result.stop_reason == "deadline"


async def test_model_claiming_a_ticket_does_not_make_one() -> None:
    result = await run(FakeToolLLM(text_turn("I have created ticket 123.")))
    assert result.ticket_id is None


# --- One ticket per request (the design choice of 24 Dec: option B) ------------------------
async def test_second_create_in_one_run_returns_the_first_ticket() -> None:
    store = InMemoryTicketStore()
    reworded = ("create_ticket", {"subject": "Other words", "description": "Same"})
    llm = FakeToolLLM(tool_turn(TICKET, TICKET), tool_turn(reworded), text_turn("Ok"))
    result = await run(llm, context(store))

    assert len(store._by_id) == 1
    assert result.ticket_id == next(iter(store._by_id.values())).id
    assert "No new ticket" in llm.seen[2][-1].content  # the model was told


async def test_ticket_survives_a_model_crash_and_the_retry_finds_it() -> None:
    store = InMemoryTicketStore()
    crash = FakeToolLLM(tool_turn(TICKET), LLMServerError("503"))
    first = await run(crash, context(store, key="same"))
    assert first.stop_reason == "llm_error"
    assert str(first.ticket_id) in first.answer  # the customer is told

    retry = FakeToolLLM(tool_turn(TICKET), text_turn("Created."))
    second = await run(retry, context(store, key="same"))
    assert second.ticket_id == first.ticket_id
    assert len(store._by_id) == 1


async def test_step_log_is_json_without_user_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = ("search_kb", {"query": "secret-query"})
    with caplog.at_level(logging.INFO):
        await run(FakeToolLLM(tool_turn(secret, ("evil-name", {})), text_turn("Ok")))

    lines = [m for m in caplog.messages if m.startswith("agent_step ")]
    steps = [json.loads(line.removeprefix("agent_step ")) for line in lines]
    assert [s["tool"] for s in steps] == ["search_kb", "unknown"]
    assert "secret-query" not in caplog.text
    assert "evil-name" not in caplog.text
