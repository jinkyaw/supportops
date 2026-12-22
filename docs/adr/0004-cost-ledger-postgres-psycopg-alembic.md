# ADR-0004: Cost ledger in Postgres, written with psycopg 3, schema managed by Alembic

- Status: accepted (Tue 22 Dec 2026)
- Deciders: Ajinkya (design: one row per question + one row per attempt, local Postgres first); Claude (libraries)

## Context

The provider bills every LLM attempt, including retries, repairs and calls that time out. Until today only calls that
returned a result were counted, and only in a log line. We need a durable record we can sum and compare with the
provider's invoice, per question and per attempt.

## Decision

1. **Two tables:** `requests` (one per question) and `llm_calls` (one per attempt, retries included), plus a view
   `request_costs` for totals. Unknown tokens or cost are `NULL`, never `0`.
2. **Postgres**, the database the project already uses for pgvector. Local: `compose.yaml`. Prod: Neon (free plan),
   connected at deploy. No `DATABASE_URL` → `NullLedger`.
3. **psycopg 3 + `psycopg_pool`** for runtime writes: the standard async Postgres driver, with server-side parameters
   (no SQL injection) and a small pool (Neon's free plan allows few connections).
4. **Alembic** to apply versioned schema files in order and remember which ran. Migrations are raw SQL in
   `op.execute`; there are **no ORM models** (SQLAlchemy is installed only because Alembic needs it).

## Alternatives considered

| Option | Why not |
|---|---|
| Log lines only (today) | Can't sum, join or reconcile reliably; retries were invisible anyway |
| SQLAlchemy ORM for the app | An extra layer for two INSERTs; we'd learn the ORM instead of the SQL. Revisit if queries grow |
| Hand-written migration runner | ~30 lines we'd own forever; Alembic is what reviewers expect and the plan uses it from week 3 |
| SQLite | Different engine from prod and no pgvector; we'd redo it in the retrieval week |
| A dedicated metering service (OpenMeter, Stripe meters) | Right for billing customers at scale; overkill before we have customers |

## Consequences

- Every deploy must run `alembic upgrade head` before the new code serves traffic (Render pre-deploy command, when Neon is wired).
- Ledger writes add one round trip (~1-5 ms local, more to Neon) per question; capped at 2 s and never fatal.
- `tenant_id` is nullable until auth lands; the tenancy week makes it `NOT NULL` and adds row-level security.
