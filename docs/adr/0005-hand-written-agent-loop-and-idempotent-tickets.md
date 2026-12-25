# ADR-0005: Hand-written agent loop; tickets are idempotent per request

- Status: accepted (Thu 24 Dec 2026)
- Deciders: Ajinkya (idempotency key, OpenAI-compatible adapter first); Claude (implementation)

## Context

`/v1/ask` makes one model call and can only answer. Support also needs actions: look up a ticket, create one. A model that
picks its own next step can loop forever, call a tool twice, or claim something it never did.

## Decision

1. **Our own loop** in `agent/loop.py`: a pure `decide()` (all stop rules) and an effectful `execute()` (runs one tool).
2. **`create_ticket` runs without asking the user, at most once per request.** A database `UNIQUE (tenant_id,
   idempotency_key)` enforces it. The key comes from the client's `Idempotency-Key` header, or is made per request.
3. **OpenAI-compatible adapter first**, because the live demo runs on Groq. Claude's adapter follows on Fri 25 Dec; until
   then `AGENT_ENABLED` with `LLM_PROVIDER=anthropic` refuses to start.
4. **Off by default** (`AGENT_ENABLED=false`).
5. **No database, no agent:** with the flag on and no `DATABASE_URL`, the server refuses to start (Ajinkya's call). In-memory
   tickets would vanish on restart, and a retry with the same key would then create a duplicate.

## Alternatives considered

| Option | Why not |
|---|---|
| LangGraph, OpenAI Agents SDK, Claude Agent SDK | The loop is small, and we want to control and explain every stop rule. Revisit when we need saved, resumable runs |
| Run `create_ticket` with no key | A retry or a second tool call creates duplicates |
| Ask the user to confirm first | Safest, but needs a saved, paused loop. A wrong ticket is cheap to close. **Required before any refund tool** |
| Hash the ticket text as the key | The model rewords the ticket on every run, so the hashes differ |
| "Don't create duplicates" in the prompt only | A request to a model, not a guarantee |

## Consequences

- A **wrong** ticket is still possible; only duplicates are prevented.
- One request can't create two different tickets, even if the user reports two problems.
- Reusing a key for a **different** question returns the old ticket. Stripe rejects this case; we don't detect it yet.
- Repeating a key re-runs the model (and pays again); only the ticket is protected, the answer isn't cached.
- Every deploy with a database must run migration 0003 before this code serves traffic.
