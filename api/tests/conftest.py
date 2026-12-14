import pytest
from fastapi.testclient import TestClient

from supportops_api.main import create_app


@pytest.fixture
def client() -> TestClient:
    """A fresh app per test, so no state leaks between tests."""
    return TestClient(create_app())
