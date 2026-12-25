"""PostgresTicketStore against a REAL Postgres: the duplicate guarantee is a
database constraint, so only a database can prove it.

Skipped when DATABASE_URL isn't set (CI sets it).
"""

import asyncio
import uuid

import pytest
from psycopg_pool import AsyncConnectionPool

from supportops_api.agent.tickets import PostgresTicketStore
from supportops_api.settings import Settings

DATABASE_URL = Settings().database_url
pytestmark = pytest.mark.skipif(DATABASE_URL is None, reason="DATABASE_URL not set")


# tenant None matters: without NULLS NOT DISTINCT this case makes 5 tickets.
@pytest.mark.parametrize("tenant", [None, "test-tenant-a"])
async def test_five_simultaneous_creates_make_one_ticket(tenant: str | None) -> None:
    key = f"test-{uuid.uuid4()}"
    async with AsyncConnectionPool(
        DATABASE_URL.get_secret_value(), min_size=5, max_size=5
    ) as pool:
        store = PostgresTicketStore(pool)
        try:
            results = await asyncio.gather(
                *(
                    store.create(
                        tenant_id=tenant, key=key, subject=f"s{i}", description="d"
                    )
                    for i in range(5)
                )
            )
            assert len({ticket.id for ticket, _ in results}) == 1
            assert [created for _, created in results].count(True) == 1

            ticket = results[0][0]
            assert await store.get(tenant_id=tenant, ticket_id=ticket.id) == ticket
            assert await store.get(tenant_id="other", ticket_id=ticket.id) is None
        finally:
            async with pool.connection() as conn:
                await conn.execute(
                    "DELETE FROM tickets WHERE idempotency_key = %s", (key,)
                )
