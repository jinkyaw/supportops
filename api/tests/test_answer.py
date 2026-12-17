"""Schema validation, repair-retry and fallback for /v1/ask.

Each test scripts the fake LLM's replies and checks how OUR code reacts.
We're not testing whether the model is smart (that's evals); we're testing
that every kind of reply is handled correctly.
"""

import logging

from fastapi.testclient import TestClient

from supportops_api.llm.errors import LLMRateLimitError
from supportops_api.main import create_app
from tests.fakes import FakeLLMClient, model_json

QUESTION = {"question": "Can I get a refund after 3 weeks?"}


# *replies collects any number of positional arguments into a tuple:
# ask_with("a", "b") -> replies == ("a", "b").
# Returns two values at once as a tuple; callers unpack: body, fake = ask_with(...)
def ask_with(*replies: str) -> tuple[dict, FakeLLMClient]:
    fake = FakeLLMClient(replies=list(replies))
    # TestClient calls the app in-process (no real server, no network).
    response = TestClient(create_app(llm_client=fake)).post("/v1/ask", json=QUESTION)
    assert response.status_code == 200  # never a 500, whatever the model says
    return response.json(), fake


def assert_fallback(body: dict) -> None:
    assert body["needs_escalation"] is True
    assert body["confidence"] == 0.0
    assert body["citations"] == []


# Every function named test_* is found and run by pytest automatically.


# 1. Valid reply: answer returned; the snippet comes from OUR chunk, not the model.
def test_valid_reply_returns_answer_with_our_snippet() -> None:
    body, fake = ask_with(model_json())

    assert body["answer"] == "Refunds are accepted within 30 days."
    assert body["citations"] == [
        {
            "source_id": "demo_refund#1",
            "snippet": "Refunds are accepted within 30 days of purchase.",
        }
    ]
    assert body["confidence"] == 0.9
    assert body["needs_escalation"] is False
    assert len(fake.calls) == 1


# 2. Bad JSON, then valid: repaired, exactly 2 calls.
def test_invalid_json_is_repaired_once() -> None:
    body, fake = ask_with(
        "Sure! Here's your answer: refunds within 30 days", model_json()
    )

    assert body["answer"] == "Refunds are accepted within 30 days."
    assert len(fake.calls) == 2


# 3. Bad twice: fallback, and we stop at 2 calls (no third attempt).
def test_invalid_twice_falls_back_after_two_calls() -> None:
    body, fake = ask_with("not json", "still not json", model_json())

    assert_fallback(body)
    assert len(fake.calls) == 2


# 4. Valid shape, invalid value: confidence 7.5 is caught by Field(ge, le).
def test_out_of_range_confidence_triggers_repair() -> None:
    body, fake = ask_with(model_json(confidence=7.5), model_json())

    assert body["confidence"] == 0.9
    assert len(fake.calls) == 2


# 5. Citation to a chunk we never sent: caught by the context validator.
def test_unknown_citation_triggers_repair() -> None:
    body, fake = ask_with(model_json(citations=["demo_fake#9"]), model_json())

    assert body["citations"][0]["source_id"] == "demo_refund#1"
    assert len(fake.calls) == 2


def test_unknown_citation_twice_falls_back() -> None:
    body, _ = ask_with(model_json(citations=["demo_fake#9"]))  # repeats every call

    assert_fallback(body)


# 6. The repair prompt tells the model what was wrong.
def test_repair_prompt_contains_the_validation_error() -> None:
    _, fake = ask_with(model_json(citations=["demo_fake#9"]), model_json())

    repair_prompt = fake.calls[1]["prompt"]
    assert "failed validation" in repair_prompt
    assert "demo_fake#9" in repair_prompt
    # Still grounded: the sources and question are re-sent.
    assert "[demo_refund#1]" in repair_prompt
    assert "Question: Can I get a refund after 3 weeks?" in repair_prompt


# 7. Logs carry error types, never the user's question or the model's text.
# caplog is a built-in pytest fixture: pytest passes it in because of the
# parameter name, and it captures log output so the test can inspect it.
def test_validation_failure_logs_types_not_text(caplog) -> None:
    secret_answer = "Customer jane@example.com card 4111"
    # `with` block: capture WARNING-and-above logs only while inside it.
    with caplog.at_level(logging.WARNING):
        ask_with(model_json(answer=secret_answer, confidence=7.5), model_json())

    logged = caplog.text
    assert "answer_validation_failed" in logged
    assert "less_than_equal" in logged  # the error type is there
    assert "refund after 3 weeks" not in logged  # the question is not
    assert "jane@example.com" not in logged  # the model's text is not


# 8. A provider failure still gives the fallback (existing behaviour).
def test_llm_error_still_falls_back() -> None:
    fake = FakeLLMClient(error=LLMRateLimitError("429", retry_after=120.0))
    # TestClient calls the app in-process (no real server, no network).
    response = TestClient(create_app(llm_client=fake)).post("/v1/ask", json=QUESTION)

    assert response.status_code == 200
    assert_fallback(response.json())


# Extra: unexpected keys mean the format wasn't followed.
def test_extra_key_triggers_repair() -> None:
    body, fake = ask_with(model_json(tenant_id="other"), model_json())

    assert "tenant_id" not in body
    assert len(fake.calls) == 2


# Extra: repeated citations are listed once, in order.
def test_duplicate_citations_are_deduplicated() -> None:
    body, _ = ask_with(
        model_json(citations=["demo_refund#1", "demo_renewal#1", "demo_refund#1"])
    )

    assert [c["source_id"] for c in body["citations"]] == [
        "demo_refund#1",
        "demo_renewal#1",
    ]


# Extra: the validator fails closed if the caller forgets the context.
def test_validator_without_context_fails_closed() -> None:
    import pytest
    from pydantic import ValidationError

    from supportops_api.answer import ModelAnswer

    # pytest.raises: the test passes only if this block raises that error
    # and its message matches.
    with pytest.raises(ValidationError, match="sent_ids missing"):
        ModelAnswer.model_validate_json(model_json())
