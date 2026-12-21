import pytest
from fastapi.testclient import TestClient

from supportops_api.llm.errors import LLMServerError
from supportops_api.main import create_app
from tests.fakes import FakeLLMClient


def test_ask_returns_answer_schema(client: TestClient) -> None:
    response = client.post("/v1/ask", json={"question": "How do I self-host Langfuse?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "answer",
        "citations",
        "confidence",
        "needs_escalation",
        "usage",
    }
    assert isinstance(body["answer"], str)
    assert isinstance(body["citations"], list)
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["needs_escalation"], bool)


def test_ask_accepts_question_at_max_length(client: TestClient) -> None:
    response = client.post("/v1/ask", json={"question": "a" * 2000})

    assert response.status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({}, id="missing-question"),
        pytest.param({"question": ""}, id="empty"),
        pytest.param({"question": "   "}, id="whitespace-only"),
        pytest.param({"question": "a" * 2001}, id="over-max-length"),
        pytest.param({"question": 123}, id="wrong-type"),
        pytest.param(
            {"question": "hi", "tenant_id": "other"}, id="client-sent-tenant-id"
        ),
    ],
)
def test_ask_rejects_invalid_request(client: TestClient, payload: dict) -> None:
    response = client.post("/v1/ask", json=payload)

    assert response.status_code == 422


def test_ask_returns_model_answer(client: TestClient, fake_llm) -> None:
    response = client.post(
        "/v1/ask", json={"question": "  How do I reset my password?  "}
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Refunds are accepted within 30 days."
    # The model gets the cleaned question (inside the grounded prompt) and a
    # bounded output budget.
    assert "Question: How do I reset my password?" in fake_llm.calls[0]["prompt"]
    assert fake_llm.calls[0]["max_tokens"] > 0


def test_ask_degrades_gracefully_when_llm_fails() -> None:
    failing = FakeLLMClient(error=LLMServerError("provider down"))
    client = TestClient(create_app(llm_client=failing))

    response = client.post("/v1/ask", json={"question": "hi"})

    # Not a 500: an honest fallback that hands off to a human.
    assert response.status_code == 200
    body = response.json()
    assert body["confidence"] == 0.0
    assert body["needs_escalation"] is True


def test_invalid_request_never_reaches_llm(client: TestClient, fake_llm) -> None:
    client.post("/v1/ask", json={"question": ""})

    # Validation rejects it first: no tokens spent on bad input.
    assert fake_llm.calls == []
