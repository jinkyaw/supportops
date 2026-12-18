import logging

from fastapi import FastAPI

from supportops_api.llm.anthropic_client import ClaudeClient
from supportops_api.llm.openai_client import OpenAIClient
from supportops_api.llm.retry import RetryingLLMClient
from supportops_api.llm.types import LLMClient
from supportops_api.routes import ask, health
from supportops_api.settings import Settings


def build_llm_client(settings: Settings) -> LLMClient:
    """Pick the provider adapter from settings and wrap it with retries."""
    timeouts = {
        "connect_timeout": settings.llm_connect_timeout_s,
        "read_timeout": settings.llm_read_timeout_s,
    }
    if settings.llm_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        inner: LLMClient = ClaudeClient(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.anthropic_model,
            **timeouts,
        )
    else:
        if settings.openai_api_key is None:
            raise RuntimeError("OPENAI_API_KEY is not set")
        inner = OpenAIClient(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.openai_model,
            base_url=settings.openai_base_url,  # Groq / Ollama / None = OpenAI
            **timeouts,
        )
    return RetryingLLMClient(
        inner,
        max_attempts=settings.llm_max_attempts,
        total_timeout_s=settings.llm_total_timeout_s,
    )


def create_app(llm_client: LLMClient | None = None) -> FastAPI:
    """App factory: build the app in a function instead of a module-level global.

    Why: each test builds a fresh app and injects a fake LLM client (no network,
    no API key), and importing this module has no side effects. Express
    equivalent: createServer().

    llm_client: pass one in tests; in production it's built from env settings,
    and startup fails fast if the API key is missing.
    """
    # title/version appear in the auto-generated docs at /docs.
    # Send our INFO logs (e.g. stream_finished ttft_ms=...) to stdout, where
    # Render/Docker collect them. Without this, Python's default level is
    # WARNING and INFO lines are silently dropped. basicConfig does nothing if
    # logging is already configured, so calling it per app is safe.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    app = FastAPI(title="SupportOps API", version="0.1.0")
    # app.state: one shared client per process (it holds a connection pool),
    # read by routes through a dependency (see routes/ask.py: get_llm_client).
    app.state.llm_client = llm_client or build_llm_client(Settings())
    # Routers = per-feature mini-apps (one file per feature in routes/).
    # Express equivalent: app.use(router).
    app.include_router(health.router)
    app.include_router(ask.router)
    return app
