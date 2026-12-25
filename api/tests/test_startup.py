"""Startup wiring tests: build the REAL provider clients (no network call).

Why this file exists (Thu 17 Dec 2026): every other test passes a fake into
create_app(llm_client=...), so build_llm_client() never ran in CI. An SDK
upgrade (anthropic 2.x / openai 3.x moved from httpx to httpx2) made startup
crash, and 36 green tests didn't notice. Fakes test logic; these test wiring.

Run:  uv run pytest tests/test_startup.py -q
"""

import pytest

from supportops_api.main import build_llm_client, create_app
from supportops_api.settings import Settings


def test_build_anthropic_client_with_dummy_key() -> None:
    """Building the Anthropic client must not raise.

    Steps (write them yourself):
    1. Make a Settings object with llm_provider="anthropic" and a dummy
       anthropic_api_key (any string; no request is sent).
    2. Call build_llm_client(settings).
    3. Assert the result is not None.

    Expect it to FAIL first with the httpx2 TypeError. Then fix
    llm/anthropic_client.py:34.
    """
    settings = Settings(llm_provider="anthropic", anthropic_api_key="sk-ant-dummy")
    client = build_llm_client(settings)
    assert client is not None


def test_build_openai_client_with_dummy_key() -> None:
    """Same for OpenAI: llm_provider="openai", dummy openai_api_key.

    Fix site if it fails: llm/openai_client.py:24.
    """
    settings = Settings(llm_provider="openai", openai_api_key="sk-openai-dummy")
    client = build_llm_client(settings)
    assert client is not None


def test_openai_client_points_at_compatible_base_url() -> None:
    """OPENAI_BASE_URL reroutes the same adapter to Groq/Ollama (ADR-0003)."""
    settings = Settings(
        llm_provider="openai",
        openai_api_key="gsk-dummy",
        openai_base_url="https://api.groq.com/openai/v1",
    )
    client = build_llm_client(settings)

    # Reaching into private attributes is acceptable in a wiring test: the
    # point is to prove the setting reaches the SDK.
    # client = Retrying -> Recording -> adapter, hence ._inner._inner.
    assert str(client._inner._inner._sdk.base_url).startswith(  # type: ignore[attr-defined]
        "https://api.groq.com/openai/v1"
    )


def test_agent_flag_with_claude_fails_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude's adapter has no tool support yet: refuse to start, don't fail on
    the first customer. Remove when the adapter lands (Fri 25 Dec)."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
    monkeypatch.setenv("AGENT_ENABLED", "true")
    with pytest.raises(RuntimeError, match="AGENT_ENABLED"):
        create_app()


def test_agent_without_a_database_fails_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory tickets vanish on restart, and a retry with the same key would
    then create a duplicate. Refuse to start instead (Ajinkya's call, 24 Dec)."""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    monkeypatch.setenv("DATABASE_URL", "")  # empty, as in .env.example
    monkeypatch.setenv("AGENT_ENABLED", "true")
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        create_app()

    # Without the agent, a missing database is still fine: only the ledger is off.
    monkeypatch.setenv("AGENT_ENABLED", "false")
    create_app()
