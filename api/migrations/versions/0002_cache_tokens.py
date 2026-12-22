"""Prompt caching: cache-write tokens on llm_calls; cached totals in the view.

Revision ID: 0002
Revises: 0001
Created: 2026-12-22

llm_calls.cached_input_tokens already exists (0001). This adds the Anthropic
cache-WRITE count (priced at 1.25x input) and exposes cache totals per request.
Both columns are PARTS of input_tokens (see LLMResult in llm/types.py).
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE llm_calls
            ADD COLUMN cache_write_input_tokens integer CHECK (cache_write_input_tokens >= 0);

        -- CREATE OR REPLACE VIEW may only ADD columns at the end, never reorder.
        CREATE OR REPLACE VIEW request_costs AS
        SELECT r.id,
               r.created_at,
               r.endpoint,
               r.outcome,
               count(c.id)                                   AS attempts,
               count(c.id) FILTER (WHERE c.status <> 'ok')   AS failed_attempts,
               coalesce(sum(c.input_tokens), 0)              AS known_input_tokens,
               coalesce(sum(c.output_tokens), 0)             AS known_output_tokens,
               CASE
                   WHEN count(c.id) = 0 THEN 0
                   WHEN count(c.id) = count(c.cost_usd) THEN sum(c.cost_usd)
               END                                           AS cost_usd,
               coalesce(sum(c.cost_usd), 0)                  AS known_cost_usd,
               coalesce(sum(c.cached_input_tokens), 0)       AS known_cached_input_tokens,
               coalesce(sum(c.cache_write_input_tokens), 0)  AS known_cache_write_input_tokens
        FROM requests r
        LEFT JOIN llm_calls c ON c.request_id = r.id
        GROUP BY r.id;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP VIEW request_costs;
        ALTER TABLE llm_calls DROP COLUMN cache_write_input_tokens;
        CREATE VIEW request_costs AS
        SELECT r.id, r.created_at, r.endpoint, r.outcome,
               count(c.id) AS attempts,
               count(c.id) FILTER (WHERE c.status <> 'ok') AS failed_attempts,
               coalesce(sum(c.input_tokens), 0) AS known_input_tokens,
               coalesce(sum(c.output_tokens), 0) AS known_output_tokens,
               CASE WHEN count(c.id) = 0 THEN 0
                    WHEN count(c.id) = count(c.cost_usd) THEN sum(c.cost_usd) END AS cost_usd,
               coalesce(sum(c.cost_usd), 0) AS known_cost_usd
        FROM requests r LEFT JOIN llm_calls c ON c.request_id = r.id
        GROUP BY r.id;
        """
    )
