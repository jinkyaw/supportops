"""Ticket storage, with "at most one ticket per request" enforced by the store.

Why idempotency lives HERE and not in the prompt or the loop: "please don't
create duplicates" is a request to a model; a unique constraint is a guarantee.

    create(key=K) ── first time ──► INSERT          -> (ticket A, created=True)
    create(key=K) ── again ───────► key exists      -> (ticket A, created=False)

The key names the user's REQUEST, not the ticket's text. The model words the
ticket differently on every run, so hashing the text would miss duplicates.
Stripe's Idempotency-Key header works the same way for payments.
"""

import uuid
from dataclasses import dataclass
from typing import Protocol

from psycopg_pool import AsyncConnectionPool


@dataclass(frozen=True)
class Ticket:
    # Random UUID, not 1, 2, 3...: until auth exists, knowing the id is the only
    # thing that lets you read a ticket, so it must be impossible to guess.
    id: uuid.UUID
    subject: str
    description: str
    status: str = "open"


class TicketStore(Protocol):
    async def create(
        self, *, tenant_id: str | None, key: str, subject: str, description: str
    ) -> tuple[Ticket, bool]:
        """Return (ticket, created). created=False: this key already had one."""
        ...

    async def get(
        self, *, tenant_id: str | None, ticket_id: uuid.UUID
    ) -> Ticket | None: ...


class InMemoryTicketStore:
    """For tests only. Tickets AND the duplicate protection disappear on restart,
    and two server processes don't share them, so main.py never uses it."""

    def __init__(self) -> None:
        # Tenant is part of both dictionary keys: no lookup can cross tenants.
        self._by_key: dict[tuple[str | None, str], Ticket] = {}
        self._by_id: dict[tuple[str | None, uuid.UUID], Ticket] = {}

    async def create(
        self, *, tenant_id: str | None, key: str, subject: str, description: str
    ) -> tuple[Ticket, bool]:
        # No `await` between the check and the write, so no other request can
        # run in between (asyncio switches tasks only at an await).
        existing = self._by_key.get((tenant_id, key))
        if existing is not None:
            return existing, False
        ticket = Ticket(id=uuid.uuid4(), subject=subject, description=description)
        self._by_key[(tenant_id, key)] = ticket
        self._by_id[(tenant_id, ticket.id)] = ticket
        return ticket, True

    async def get(
        self, *, tenant_id: str | None, ticket_id: uuid.UUID
    ) -> Ticket | None:
        return self._by_id.get((tenant_id, ticket_id))


class PostgresTicketStore:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def create(
        self, *, tenant_id: str | None, key: str, subject: str, description: str
    ) -> tuple[Ticket, bool]:
        ticket = Ticket(id=uuid.uuid4(), subject=subject, description=description)
        async with self._pool.connection() as conn, conn.transaction():
            # One atomic statement. "SELECT, then INSERT if missing" has a race:
            # two requests can both see nothing and both insert.
            cur = await conn.execute(
                "INSERT INTO tickets (id, tenant_id, idempotency_key, subject,"
                " description) VALUES (%s, %s, %s, %s, %s)"
                " ON CONFLICT (tenant_id, idempotency_key) DO NOTHING RETURNING id",
                (ticket.id, tenant_id, key, subject, description),
            )
            if await cur.fetchone() is not None:
                return ticket, True
            # IS NOT DISTINCT FROM = "equal, and NULL equals NULL". Plain `=`
            # never matches a NULL tenant_id.
            cur = await conn.execute(
                "SELECT id, subject, description, status FROM tickets"
                " WHERE tenant_id IS NOT DISTINCT FROM %s AND idempotency_key = %s",
                (tenant_id, key),
            )
            row = await cur.fetchone()
        if row is None:  # deleted between the two statements
            raise RuntimeError("ticket conflict, but no existing ticket")
        return Ticket(*row), False  # *row: the 4 columns, in field order

    async def get(
        self, *, tenant_id: str | None, ticket_id: uuid.UUID
    ) -> Ticket | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id, subject, description, status FROM tickets"
                " WHERE tenant_id IS NOT DISTINCT FROM %s AND id = %s",
                (tenant_id, ticket_id),
            )
            row = await cur.fetchone()
        return Ticket(*row) if row else None
