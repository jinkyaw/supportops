import pytest
from fastapi.testclient import TestClient


def test_ask_returns_answer_schema(client: TestClient) -> None:
    response = client.post("/v1/ask", json={"question": "How do I self-host Langfuse?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "citations", "confidence", "needs_escalation"}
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
