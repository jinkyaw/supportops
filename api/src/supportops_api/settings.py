"""Typed settings read from environment variables (and api/.env locally).

Fail fast: a missing API key for the selected provider stops startup with a
clear error, instead of failing on the first user request.
"""

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    # SecretStr: prints as '**********' in logs and reprs, so keys don't leak.
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Cheap, fast models are the right default for support answers.
    anthropic_model: str = "claude-haiku-5-5"
    # Check the current model list on developers.openai.com before relying on it.
    openai_model: str = "gpt-5-mini"
    # Any OpenAI-COMPATIBLE server reuses OpenAIClient by changing this URL
    # (ADR-0003). None = the real OpenAI API. Examples:
    #   Groq (hosted, free tier): https://api.groq.com/openai/v1
    #   Ollama (local, free):     http://localhost:11434/v1
    openai_base_url: str | None = None
    llm_connect_timeout_s: float = 5.0
    # Support chat: users give up after ~10-20 s. Per-attempt read timeout,
    # plus a total budget across all retries.
    llm_read_timeout_s: float = 20.0
    llm_total_timeout_s: float = 30.0
    llm_max_attempts: int = 3
    # Postgres for the cost ledger, e.g. postgresql://user:pass@host:5432/db.
    # SecretStr: the URL contains the password. None = no ledger (NullLedger),
    # logged once at startup. Local: ../compose.yaml. Prod: Neon (ADR-0004).
    database_url: SecretStr | None = None
    # Agent (POST /v1/agent). Off by default: without the flag the route doesn't
    # exist (404), so shipping the code is separate from turning it on.
    agent_enabled: bool = False
    agent_max_iterations: int = 5  # model turns per question: caps cost
    agent_tool_timeout_s: float = 5.0  # one tool run
    agent_total_timeout_s: float = 60.0  # the whole loop: caps the user's wait
