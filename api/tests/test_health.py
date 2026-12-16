from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    # Arrange: `client` fixture (conftest.py) = fresh app with a fake LLM,
    # so no API key is needed.

    # Act
    response = client.get("/health")

    # Assert
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
