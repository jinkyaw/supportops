import pytest
from fastapi.testclient import TestClient

from supportops_api.main import create_app
from tests.fakes import FakeLLMClient


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def client(fake_llm: FakeLLMClient) -> TestClient:
    """A fresh app per test with a fake LLM injected: no network, no API key,
    no state leaking between tests."""
    return TestClient(create_app(llm_client=fake_llm))
