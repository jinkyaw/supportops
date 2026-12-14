# ADR-0002: The server resolves the tenant from the authenticated identity

- **Status:** Proposed (draft by Claude, to be rewritten in my own words before it's accepted)
- **Date:** 2026-12-14
- **Deciders:** Ajinkya

## Context

SupportOps is multi-tenant: each demo tenant (one OSS project) has its own documents, tickets, traces and budgets.
A cross-tenant leak (tenant A's answer citing tenant B's docs) is the worst failure this system can have.
Every DB query, cache key, tool call and trace must be scoped to exactly one tenant.

We have to decide where `tenant_id` comes from on each request. `/v1/ask` is a stub today and auth doesn't exist yet,
but the request contract we publish now is hard to change later.

## Decision

1. **The tenant is derived on the server from the authenticated principal, never trusted from client input.**
   - Default: an API key or JWT maps to exactly one tenant (a signed `tenant_id` claim, or a server-side key lookup).
   - Users in several tenants: the client may *select* a tenant with a header, but the server **must verify membership**
     against the authenticated principal before using it (the same pattern as Stripe Connect's `Stripe-Account` header).
2. **`tenant_id` is never a field in a request body model.**
3. **One seam:** endpoints never read the tenant themselves. They receive it from a single FastAPI dependency
   (`Depends`) that returns a resolved tenant context. Today that dependency can be a stub; later it validates the
   JWT/API key. Changing the auth mechanism changes one function, not every endpoint.
4. The resolved tenant flows from that one place into: Postgres RLS (session setting per transaction), cache keys
   (tenant as key prefix), tool-call arguments, and log/trace attributes.
5. A request for a tenant the principal doesn't belong to returns **404**, not 403, so the response doesn't reveal that
   the tenant exists. *(Ajinkya: confirm or change after the challenge question.)*

**Today (Dec 14):** `/v1/ask` has no tenant handling yet, and its request model has no `tenant_id`. The dependency is
added when the tenancy work lands, without changing the public contract.

## Alternatives considered

| Option | Why not |
|---|---|
| `tenant_id` in the JSON body | Spoofable by editing one field; mixes security context with business payload; every endpoint must remember to check it; GET has no body; ends up in payload logs |
| `X-Tenant-ID` header on its own | Still client-asserted, so just as spoofable as the body field. Acceptable only as a *selector* checked against auth (Decision 1) |
| Subdomain per tenant (`acme.supportops.dev`) | A valid routing/branding choice, but still needs an auth check; adds DNS/TLS work with no demo benefit now |
| Separate database or schema per tenant | Strongest isolation but expensive to operate at this stage; RLS plus isolation tests is the planned approach. Revisit for an enterprise tenant asking for physical isolation |

## Consequences

**Positive**
- A client can't reach another tenant's data by changing a value; the trust boundary is the auth layer.
- One dependency is the single place to test, audit and change tenant resolution.
- Isolation tests can target that one seam plus RLS (defence in depth: app layer and DB layer).

**Negative / risks**
- Until auth exists, local and demo requests need a dev-only way to pick a tenant. That path must be off in production
  and covered by a test.
- Forgetting to thread the tenant into a cache key or tool call is still possible. Mitigation: isolation tests,
  plus cache and tool helpers that *require* a tenant argument.

## Revisit when

- Real auth lands (choose API keys vs JWT/OIDC, and how keys are hashed and rotated).
- An enterprise tenant needs physical isolation (schema or database per tenant).
