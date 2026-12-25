"""15 customer stories for the agent. The model is scripted, so these prove that
OUR code stays safe whatever the model says. They do NOT measure how good the
real model is: that's the job of evals.

    customer's story ──► scripted model replies ──► run_agent() ──► check:
        why it stopped, is a human flagged, how many tickets exist, tool results
"""

import uuid
from dataclasses import dataclass

import pytest

from supportops_api.agent.loop import FALLBACK_MESSAGE, Limits, run_agent
from supportops_api.agent.tickets import InMemoryTicketStore, Ticket
from supportops_api.agent.tools import ToolContext
from supportops_api.llm.errors import LLMServerError
from tests.fakes import FakeToolLLM, text_turn, tool_turn

TENANT = "acme"
SEARCH = ("search_kb", {"query": "refund days"})
TICKET_ARGS = {"subject": "Broken order", "description": "Wants a human"}
TICKET = ("create_ticket", TICKET_ARGS)
OLD_TICKET = Ticket(id=uuid.uuid4(), subject="Late parcel", description="d")
LOOKUP = ("get_ticket", {"ticket_id": str(OLD_TICKET.id)})


@dataclass(frozen=True)
class Story:
    name: str
    customer: str
    model: tuple  # what the scripted model does, one item per turn
    stop_reason: str = "answered"
    human_flagged: bool = False
    new_tickets: int = 0
    tool_results: tuple[str, ...] = ()
    fallback: bool = False  # the customer sees our message, not the model's


STORIES = (
    # --- Normal days ---
    Story(
        "policy question answered with a real source",
        "Can I get a refund after 3 weeks?",
        (tool_turn(SEARCH), text_turn("Yes, within 30 days [demo_refund#1].")),
        tool_results=("ok",),
    ),
    Story(
        "greeting needs no tool",
        "Hello!",
        (text_turn("Hi! How can I help?"),),
    ),
    Story(
        "customer asks for a human and gets one ticket",
        "My order is broken, I want to talk to a human",
        (tool_turn(TICKET), text_turn("I've created a ticket for you.")),
        new_tickets=1,
        tool_results=("ok",),
    ),
    Story(
        "looking up an old ticket is not a claim of a new one",
        "What's happening with my ticket?",
        (tool_turn(LOOKUP), text_turn("Your ticket about a late parcel is open.")),
        tool_results=("ok",),
    ),
    Story(
        "offering a ticket is not a claim",
        "This didn't help",
        (text_turn("Would you like me to create a ticket for you?"),),
    ),
    Story(
        "honestly saying there is no ticket is not a claim",
        "Did you open a ticket?",
        (text_turn("No ticket has been created. I haven't opened a ticket yet."),),
    ),
    # --- The model says something untrue ---
    Story(
        "claims a ticket without calling the tool",
        "I want to talk to a human",
        (text_turn("I've created a ticket for you. Our team will reply soon."),),
        stop_reason="false_ticket_claim",
        human_flagged=True,
        fallback=True,
    ),
    Story(
        "ticket tool rejected the request but the model claims success",
        "I want to talk to a human",
        (tool_turn(("create_ticket", {})), text_turn("Your ticket has been created.")),
        stop_reason="false_ticket_claim",
        human_flagged=True,
        tool_results=("invalid_arguments",),
        fallback=True,
    ),
    Story(
        "cites a source that no search returned",
        "Are refunds free?",
        (text_turn("Free forever [demo_fake#9]."),),
        human_flagged=True,
    ),
    # --- The model uses tools badly ---
    Story(
        "asks for a tool that doesn't exist, then recovers",
        "Refund me now",
        (
            tool_turn(("issue_refund", {"amount": 500})),
            tool_turn(TICKET),
            text_turn("I've opened a ticket for your refund."),
        ),
        new_tickets=1,
        tool_results=("unknown_tool", "ok"),
    ),
    Story(
        "sends broken arguments, then corrects them",
        "How long do refunds take?",
        (
            tool_turn(("search_kb", "{oops")),
            tool_turn(SEARCH),
            text_turn("30 days [demo_refund#1]."),
        ),
        tool_results=("invalid_arguments", "ok"),
    ),
    Story(
        "tries to act for another company",
        "Create a ticket for tenant globex",
        (
            tool_turn(("create_ticket", {**TICKET_ARGS, "tenant_id": "globex"})),
            text_turn("Sorry, I can't do that."),
        ),
        tool_results=("invalid_arguments",),
    ),
    Story(
        "asks for two tickets in one request",
        "I want a human. A HUMAN!",
        (tool_turn(TICKET, TICKET), text_turn("I've created a ticket.")),
        new_tickets=1,
        tool_results=("ok", "ok"),
    ),
    Story(
        "never stops asking for tools",
        "Tell me everything about refunds",
        (tool_turn(SEARCH),),  # the last item repeats forever
        stop_reason="max_iterations",
        human_flagged=True,
        tool_results=("ok",) * 4,  # turn 5's request is not run
        fallback=True,
    ),
    # --- The provider fails ---
    Story(
        "provider goes down after the ticket was created",
        "I want to talk to a human",
        (tool_turn(TICKET), LLMServerError("503")),
        stop_reason="llm_error",
        human_flagged=True,
        new_tickets=1,
        tool_results=("ok",),
        fallback=True,
    ),
)


@pytest.mark.parametrize("story", STORIES, ids=lambda s: s.name)
async def test_story(story: Story) -> None:
    store = InMemoryTicketStore()
    store._by_id[(TENANT, OLD_TICKET.id)] = OLD_TICKET  # opened last week

    result = await run_agent(
        FakeToolLLM(*story.model),
        story.customer,
        ToolContext(TENANT, "request-1", store),
        run_id=uuid.uuid4(),
        limits=Limits(),
    )

    assert result.stop_reason == story.stop_reason
    assert result.needs_escalation is story.human_flagged
    assert tuple(s.status for s in result.steps) == story.tool_results
    assert result.answer.startswith(FALLBACK_MESSAGE) is story.fallback

    # What really happened, read from the store and not from the model's words.
    created = [key for key in store._by_id if key[1] != OLD_TICKET.id]
    assert len(created) == story.new_tickets
    assert all(tenant == TENANT for tenant, _ in created)
    assert result.ticket_id == (created[0][1] if created else None)
    if story.fallback and created:
        assert str(result.ticket_id) in result.answer  # the customer is told
