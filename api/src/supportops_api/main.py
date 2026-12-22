import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from psycopg_pool import AsyncConnectionPool

from supportops_api.ledger import Ledger, NullLedger, PostgresLedger, RecordingLLMClient
from supportops_api.llm.anthropic_client import ClaudeClient
from supportops_api.llm.openai_client import OpenAIClient
from supportops_api.llm.retry import RetryingLLMClient
from supportops_api.llm.types import LLMClient
from supportops_api.routes import ask, health
from supportops_api.settings import Settings

logger = logging.getLogger(__name__)


def build_llm_client(settings: Settings) -> LLMClient:
    """Pick the provider adapter from settings and wrap it with retries."""
    timeouts = {
        "connect_timeout": settings.llm_connect_timeout_s,
        "read_timeout": settings.llm_read_timeout_s,
    }
    if settings.llm_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        model = settings.anthropic_model
        inner: LLMClient = ClaudeClient(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.anthropic_model,
            **timeouts,
        )
    else:
        if settings.openai_api_key is None:
            raise RuntimeError("OPENAI_API_KEY is not set")
        model = settings.openai_model
        inner = OpenAIClient(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.openai_model,
            base_url=settings.openai_base_url,  # Groq / Ollama / None = OpenAI
            **timeouts,
        )
    # Order matters: Retrying(Recording(adapter)). Recording sits BELOW the
    # retries, so every attempt becomes its own llm_calls row (ledger.py).
    return RetryingLLMClient(
        RecordingLLMClient(inner, model=model),
        max_attempts=settings.llm_max_attempts,
        total_timeout_s=settings.llm_total_timeout_s,
    )


def build_ledger(settings: Settings) -> tuple[Ledger, AsyncConnectionPool | None]:
    """PostgresLedger if DATABASE_URL is set, else NullLedger (logged loudly)."""
    if settings.database_url is None:
        logger.warning("ledger_disabled reason=DATABASE_URL_not_set")
        return NullLedger(), None
    # open=False: the pool connects in the lifespan below, not at import/build
    # time, so building the app never blocks on the network.
    # max_size=5: Neon's free plan allows few connections; one ledger write
    # holds a connection for a few milliseconds.
    pool = AsyncConnectionPool(
        settings.database_url.get_secret_value(), min_size=1, max_size=5, open=False
    )
    return PostgresLedger(pool), pool


def create_app(
    llm_client: LLMClient | None = None, ledger: Ledger | None = None
) -> FastAPI:
    """App factory: build the app in a function instead of a module-level global.

    Why: each test builds a fresh app and injects a fake LLM client (no network,
    no API key), and importing this module has no side effects. Express
    equivalent: createServer().

    llm_client: pass one in tests; in production it's built from env settings,
    and startup fails fast if the API key is missing.
    ledger: pass one in tests. If a test passes only llm_client, the ledger is a
    NullLedger, so no test ever writes to a real database by accident.
    """
    # title/version appear in the auto-generated docs at /docs.
    # Send our INFO logs (e.g. stream_finished ttft_ms=...) to stdout, where
    # Render/Docker collect them. Without this, Python's default level is
    # WARNING and INFO lines are silently dropped. basicConfig does nothing if
    # logging is already configured, so calling it per app is safe.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    pool: AsyncConnectionPool | None = None
    if ledger is None:
        if llm_client is not None:
            ledger = NullLedger()
        else:
            ledger, pool = build_ledger(Settings())

    # lifespan: code around the server's life. Before `yield` = startup, after
    # = shutdown. The pool opens once per process and closes cleanly on deploy.
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if pool is not None:
            # wait=False: if the DB is down at startup, the API still starts
            # and answers; ledger writes fail and are logged (record_safely).
            await pool.open(wait=False)
        yield
        if pool is not None:
            await pool.close()

    app = FastAPI(title="SupportOps API", version="0.1.0", lifespan=lifespan)
    # app.state: one shared client per process (it holds a connection pool),
    # read by routes through a dependency (see routes/ask.py: get_llm_client).
    app.state.llm_client = llm_client or build_llm_client(Settings())
    app.state.ledger = ledger
    # Routers = per-feature mini-apps (one file per feature in routes/).
    # Express equivalent: app.use(router).
    app.include_router(health.router)
    app.include_router(ask.router)
    return app
