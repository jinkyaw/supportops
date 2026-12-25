"""/v1/ask reports the tokens and cost of every LLM call it made."""

import logging
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from supportops_api.ledger import RecordingLLMClient
from supportops_api.llm.errors import LLMServerError
from supportops_api.llm.types import LLMResult
from supportops_api.main import create_app
from tests.fakes import FakeLLMClient, model_json

GROQ_MODEL = "qwen/qwen3.8-27b"  # $0.80 input, $4.00 output per million


class ScriptedLLM(FakeLLMClient):
    """Returns the given results in order; an LLMError in the list is raised."""

    def __init__(self, script: list[LLMResult | LLMServerError]) -> None:
        super().__init__()
        self.script = script

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        item = self.script.pop(0)
        if isinstance(item, LLMServerError):
            raise item
        return item


def result(text: str, input_tokens: int, output_tokens: int) -> LLMResult:
    return LLMResult(
        text=text,
        model=GROQ_MODEL,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def ask(llm: FakeLLMClient) -> dict:
    # Same layering as main.py: usage is computed from what this layer records.
    recorded = RecordingLLMClient(llm, model=GROQ_MODEL)
    client = TestClient(create_app(llm_client=recorded))
    response = client.post("/v1/ask", json={"question": "secret-question"})
    assert response.status_code == 200
    return response.json()


def test_usage_covers_the_repair_call() -> None:
    body = ask(
        ScriptedLLM([result("not json", 800, 200), result(model_json(), 1100, 150)])
    )

    usage = body["usage"]
    assert usage["input_tokens"] == 1900
    assert usage["output_tokens"] == 350
    assert usage["llm_calls"] == 2
    assert isinstance(usage["cost_usd"], str)  # exact text, not a JSON float
    # 1900 x $0.80/1M + 350 x $4/1M = 0.00152 + 0.0014
    assert Decimal(usage["cost_usd"]) == Decimal("0.00292")


def test_failed_attempt_is_counted_and_makes_the_cost_unknown() -> None:
    body = ask(ScriptedLLM([result("not json", 800, 200), LLMServerError("down")]))

    assert body["needs_escalation"] is True  # the user got the fallback...
    usage = body["usage"]
    assert usage["llm_calls"] == 2  # ...and BOTH attempts are visible
    assert usage["input_tokens"] == 800  # known tokens: call 1 only
    # Call 2 may have been billed. "Unknown" is honest; call 1's cost alone
    # would look like the full price. Same rule as the request_costs view.
    assert usage["cost_usd"] is None


def test_unknown_model_still_answers_with_no_cost() -> None:
    body = ask(FakeLLMClient())  # its model is "fake", which has no price

    assert body["answer"] == "Refunds are accepted within 30 days."
    assert body["usage"]["cost_usd"] is None
    assert body["usage"]["llm_calls"] == 1


def test_log_line_has_usage_but_not_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        ask(ScriptedLLM([result(model_json(), 800, 200)]))

    lines = [m for m in caplog.messages if m.startswith("ask_finished")]
    assert len(lines) == 1
    assert "input_tokens=800" in lines[0]
    assert "secret-question" not in caplog.text
