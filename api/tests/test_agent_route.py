"""POST /v1/agent over HTTP: feature flag, idempotency header, usage, ledger."""

import uuid

import pytest
from fastapi.testclient import TestClient

from supportops_api.agent.tickets import InMemoryTicketStore
from supportops_api.ledger import RecordingLLMClient
from supportops_api.llm.errors import LLMServerError
from supportops_api.llm.retry import RetryingLLMClient
from supportops_api.main import create_app
from tests.fakes import FakeToolLLM, InMemoryLedger, text_turn, tool_turn

QUESTION = {"question": "I want to talk to a human"}
TICKET = ("create_ticket", {"subject": "Human", "description": "Wants a human"})


async def no_sleep(_seconds: float) -> None: ...


def build(*script) -> tuple[TestClient, InMemoryLedger, InMemoryTicketStore]:
    ledger, store = InMemoryLedger(), InMemoryTicketStore()
    llm = RetryingLLMClient(
        RecordingLLMClient(FakeToolLLM(*script), model="fake-model"), sleep=no_sleep
    )
    app = create_app(
        llm_client=llm, ledger=ledger, agent_enabled=True, ticket_store=store
    )
    return TestClient(app), ledger, store


def test_flag_off_means_no_route(client: TestClient) -> None:
    assert client.post("/v1/agent", json=QUESTION).status_code == 404


def test_ticket_run_reports_steps_usage_and_ledger_row() -> None:
    client, ledger, store = build(tool_turn(TICKET), text_turn("A human will reply."))
    body = client.post("/v1/agent", json=QUESTION).json()

    assert body["stop_reason"] == "answered"
    assert [uuid.UUID(body["ticket_id"])] == [t.id for t in store._by_id.values()]
    assert body["steps"][0]["tool"] == "create_ticket"
    assert (body["usage"]["llm_calls"], body["usage"]["input_tokens"]) == (2, 200)
    [request] = ledger.requests
    assert (request.endpoint, request.outcome) == ("agent", "answered")
    assert len(ledger.calls[0]) == 2


def test_retried_model_call_is_counted_and_runs_no_tool_twice() -> None:
    client, ledger, store = build(
        tool_turn(TICKET), LLMServerError("503"), text_turn("Done.")
    )
    body = client.post("/v1/agent", json=QUESTION).json()

    assert [c.status for c in ledger.calls[0]] == ["ok", "server_error", "ok"]
    assert len(body["steps"]) == 1
    assert len(store._by_id) == 1


@pytest.mark.parametrize(("same_key", "tickets"), [(True, 1), (False, 2)])
def test_http_retry_with_and_without_the_same_key(same_key: bool, tickets: int) -> None:
    client, _, store = build(
        tool_turn(TICKET), text_turn("Ok"), tool_turn(TICKET), text_turn("Ok")
    )
    key = str(uuid.uuid4())
    headers = {"Idempotency-Key": key} if same_key else {}
    for _ in range(2):
        client.post("/v1/agent", json=QUESTION, headers=headers)
    assert len(store._by_id) == tickets


def test_guessable_key_and_client_sent_tenant_are_rejected() -> None:
    client, _, _ = build(text_turn("Ok"))
    bad_key = client.post("/v1/agent", json=QUESTION, headers={"Idempotency-Key": "1"})
    bad_body = client.post("/v1/agent", json={**QUESTION, "tenant_id": "acme"})
    assert (bad_key.status_code, bad_body.status_code) == (422, 422)
