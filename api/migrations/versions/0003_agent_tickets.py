"""Agent: tickets table, and 'agent' as a ledger endpoint.

Revision ID: 0003
Revises: 0002
Created: 2026-12-24

The UNIQUE constraint is what makes create_ticket safe to repeat: the database,
not the model, guarantees one ticket per request.
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE tickets (
            id               uuid PRIMARY KEY,
            tenant_id        text,           -- NULL until auth lands (ADR-0002)
            idempotency_key  text NOT NULL,  -- names the user's request
            subject          text NOT NULL,
            description      text NOT NULL,
            status           text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
            created_at       timestamptz NOT NULL DEFAULT now(),
            -- NULLS NOT DISTINCT (Postgres 15+): normally two NULLs count as
            -- different, so with tenant_id NULL the constraint would do nothing.
            UNIQUE NULLS NOT DISTINCT (tenant_id, idempotency_key)
        );

        ALTER TABLE requests DROP CONSTRAINT requests_endpoint_check;
        ALTER TABLE requests ADD CONSTRAINT requests_endpoint_check
            CHECK (endpoint IN ('ask', 'ask_stream', 'agent'));
        """
    )


def downgrade() -> None:
    # NOT VALID: keep any existing 'agent' rows (cost history), block new ones.
    op.execute(
        """
        ALTER TABLE requests DROP CONSTRAINT requests_endpoint_check;
        ALTER TABLE requests ADD CONSTRAINT requests_endpoint_check
            CHECK (endpoint IN ('ask', 'ask_stream')) NOT VALID;
        DROP TABLE tickets;
        """
    )
