# ADR-0001: Monorepo with one project per app

- **Status:** Proposed (draft by Claude, to be rewritten in my own words before it's accepted)
- **Date:** 2026-12-14
- **Deciders:** Ajinkya

## Context

SupportOps has a Python API (FastAPI) and a TypeScript console (Next.js), with infrastructure code (Terraform, Helm) to come.
These parts have different languages, package managers, test runners and deploy artifacts.
We want:

- one repo, so a reviewer sees the whole system and one change can touch the API and the UI together
- a CI pipeline that runs ruff and pytest on every push
- small, cache-friendly Docker images (the API Dockerfile is due Tue Dec 15)

## Decision

One repository, with **each deployable app as its own project in its own folder**:

```
supportops/
├── api/          own uv project: pyproject.toml, uv.lock, src/, tests/, Dockerfile
├── web/          own Node project: package.json (placeholder until the Next.js shell lands)
├── infra/        Terraform / Helm
├── docs/adr/     decision records
├── compose.yaml  local wiring of api + postgres (+ web later)
└── .github/workflows/
```

- The API Docker build context is `api/` only.
- The CI job for the API runs with `working-directory: api`: install uv, `uv sync --locked`, `ruff check`, `ruff format --check`, `pytest`.
- `uv.lock` is committed; `.venv/` is not.

## Alternatives considered

| Option | Why not (now) |
|---|---|
| One root Python project for the whole repo | Mixes Python and Node tooling; every Docker build sees the whole repo (bigger context, cache invalidated by unrelated changes); frontend churn touches the Python lockfile |
| Separate repos (polyrepo) | Cross-cutting changes (API contract + UI) need two PRs and version coordination; harder for a reviewer to see the system |
| uv workspace (root `pyproject.toml` with members) | The right tool once there are 2+ Python packages sharing code. Today there is one, so it adds structure with no benefit |
| Bazel / Pants / Turborepo | Built for hundreds of packages and remote build caching. Too much tooling for 2 apps |

## Consequences

**Positive**
- Each app uses its native tooling (uv, npm/pnpm) without compromise.
- Docker images contain only what they run; layer cache survives changes elsewhere in the repo.
- CI can later add `paths:` filters so a `web/` change doesn't run API tests.

**Negative / risks**
- Sharing Python code between services needs a migration step (see Revisit).
- The API contract is duplicated in Python (pydantic) and TypeScript (UI types) unless we generate TS types from the OpenAPI spec.

## Revisit when

- A second Python service (e.g. the eval runner or a worker) needs to import the API's models. Then: move to a uv workspace (`api/`, `worker/`, `libs/shared/`) with one lockfile. See https://docs.astral.sh/uv/concepts/projects/workspaces/
- The UI starts consuming the API in earnest. Then: decide on OpenAPI to TypeScript type generation.
