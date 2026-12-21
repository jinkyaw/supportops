# SupportOps Copilot

> Staff at small businesses lose time searching scattered documents to answer customer questions, and wrong answers cost money. SupportOps drafts a reply with its sources, and staff approve it before anything is sent.

**Live demo API:** https://supportops-yx5z.onrender.com/docs (interactive: click an endpoint, then "Try it out")

> Demo notes: free hosting sleeps when idle, so the first request can take up to a minute to wake it.
> The demo answers from a few public sample documents. Please don't enter personal information.

---

## Try it in 30 seconds

**A normal answer**, citing the document it came from:

```bash
curl -s -X POST https://supportops-yx5z.onrender.com/v1/ask \
  -H 'content-type: application/json' \
  -d '{"question": "How long do I have to get a refund?"}'
```
```json
{"answer": "Refunds are accepted within 30 days of purchase.",
 "citations": [{"source_id": "demo_refund#1", "snippet": "Refunds are accepted within 30 days of purchase."}],
 "confidence": 1.0, "needs_escalation": false,
 "usage": {"input_tokens": ..., "output_tokens": ..., "cost_usd": "...", "llm_calls": 1}}
```

**Streaming**, with the answer arriving word by word like a chat app:

```bash
curl -N -X POST https://supportops-yx5z.onrender.com/v1/ask/stream \
  -H 'content-type: application/json' \
  -d '{"question": "How do I reset my password?"}'
```
```
event: token
data: {"text": "Reset your password"}
...
event: done
data: {"citations": [{"source_id": "demo_password#1", ...}], "needs_escalation": false, "citation_warning": false}
```

**A question the documents don't answer:** it says so and hands off to a human instead of guessing.

```bash
curl -s -X POST https://supportops-yx5z.onrender.com/v1/ask \
  -H 'content-type: application/json' -d '{"question": "Do you sell gift cards?"}'
# -> "The provided sources do not contain information...", "needs_escalation": true
```

---

## What's interesting under the hood

```
 customer question
        │
        ▼
 API (FastAPI) ── validates input; rejects a client-supplied tenant_id (tenant comes from auth, never the body)
        │
        ▼
 retrieval ── the documents WE send the model (our list of valid sources)
        │
        ▼
 model gateway ── retries with backoff + jitter, time budget, provider-neutral
        │         (Groq / OpenAI / Anthropic / local Ollama: one config switch)
        ▼
 answer check ── every citation must be a document we actually sent; snippets come
        │        from our store, never from the model. Bad output -> one repair -> honest fallback
        ▼
 JSON answer  or  live stream (SSE) with a final citation audit
```

- **No invented sources.** The model can only cite documents we gave it. Citation text is looked up by our code, so it can't be misquoted.
- **Streaming done safely.** Text streams immediately. Citations are checked when the stream ends, and an unverifiable answer is flagged for a human instead of silently trusted. Retries happen only before the first word, so users never see two answers glued together.
- **Honest failure.** If the model is down or rate-limited, the user gets a clear "a support agent will follow up", never a crash.
- **Cost-aware.** Every `/v1/ask` answer reports its tokens and list-price cost, including repair calls. If the user closes the page mid-answer, generation stops upstream, so no tokens are paid for nothing. The whole demo runs on free tiers.
- **Privacy by default.** No question or answer text in logs. The model provider doesn't train on inputs, and zero data retention is on ([ADR-0003](docs/adr/0003-openai-compatible-providers.md)).

A full walkthrough of the request flow is in [docs/flow.md](docs/flow.md). Decisions are recorded as ADRs in [docs/adr/](docs/adr/).

---

## Stack

Python 3.12 · FastAPI · Pydantic v2 · pytest · Docker · Render · Groq (open models) · Next.js UI and Postgres + pgvector are next.

## Run locally

```bash
cd api
cp .env.example .env        # add a provider key (or point it at a local Ollama)
uv sync
uv run pytest -q            # all tests run offline with a fake model
uv run uvicorn --factory supportops_api.main:create_app --reload
```

## Status (v0.1)

- **Built:** answer API with citation validation, streaming endpoint, retries and fallbacks, Docker image, live deploy.
- **Next:** chat UI, real document search (keyword + semantic), multi-tenant data isolation, an evaluation suite, and staff approval before replies are sent.
- The problem statement is still a hypothesis, not yet tested with business owners.
