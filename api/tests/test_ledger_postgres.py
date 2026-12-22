"""PostgresLedger against a REAL Postgres (fakes test logic, not wiring).

Needs DATABASE_URL and the migration applied:
    docker compose -f ../compose.yaml up -d db && uv run alembic upgrade head
Skipped when DATABASE_URL isn't set (e.g. CI until it gets a Postgres service).

Run:  uv run pytest tests/test_ledger_postgres.py -q
"""

import uuid
from decimal import Decimal

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from supportops_api.ledger import CallRecord, PostgresLedger, RequestRecord
from supportops_api.settings import Settings

DATABASE_URL = Settings().database_url
pytestmark = pytest.mark.skipif(DATABASE_URL is None, reason="DATABASE_URL not set")


@pytest.fixture
async def pool():
    async with AsyncConnectionPool(
        DATABASE_URL.get_secret_value(), min_size=1, max_size=2
    ) as p:
        yield p


def call(attempt: int, status: str, cost: str | None, tokens: int | None) -> CallRecord:
    return CallRecord(
        attempt=attempt,
        model="claude-haiku-5-5",
        status=status,
        input_tokens=tokens,
        output_tokens=tokens,
        cached_input_tokens=tokens // 2
        if tokens
        else None,  # half the prompt was a cache hit
        cache_write_input_tokens=None,
        cost_usd=Decimal(cost) if cost else None,
        latency_ms=10,
    )


async def test_request_and_attempts_land_and_view_is_honest(
    pool: AsyncConnectionPool,
) -> None:
    request = RequestRecord(
        id=uuid.uuid4(),
        tenant_id=None,
        endpoint="ask",
        outcome="fallback_llm_error",
        latency_ms=1234,
    )
    try:
        await PostgresLedger(pool).record(
            request, [call(1, "ok", "0.00036", 1000), call(2, "timeout", None, None)]
        )
        async with pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT attempts, failed_attempts, known_input_tokens, known_cached_input_tokens,"
                    " cost_usd, known_cost_usd"
                    " FROM request_costs WHERE id = %s",
                    (request.id,),
                )
            ).fetchone()
        # One timeout makes the total UNKNOWN (NULL); the lower bound is still there.
        assert row == (2, 1, 1000, 500, None, Decimal("0.00036000"))
    finally:
        async with pool.connection() as conn:
            await conn.execute(
                "DELETE FROM requests WHERE id = %s", (request.id,)
            )  # cascades


async def test_bad_attempt_rolls_back_the_request_row(
    pool: AsyncConnectionPool,
) -> None:
    """One transaction: if an llm_calls row is rejected, the requests row is too."""
    request = RequestRecord(
        id=uuid.uuid4(),
        tenant_id=None,
        endpoint="ask",
        outcome="answered",
        latency_ms=5,
    )
    with pytest.raises(
        psycopg.errors.CheckViolation
    ):  # status "exploded" is not allowed
        await PostgresLedger(pool).record(request, [call(1, "exploded", None, None)])
    async with pool.connection() as conn:
        found = await (
            await conn.execute(
                "SELECT count(*) FROM requests WHERE id = %s", (request.id,)
            )
        ).fetchone()
    assert found == (0,)
