# SupportOps API: how a request flows (living document)

> **What this is:** one page that shows how the SupportOps API works today, end to end:
> what happens at startup, what happens to one `POST /v1/ask` request, where each step lives in the code,
> and what happens when something fails.
> **Rule:** update this file in the same commit as every feature that changes the flow.
>
> Last updated: Thu 24 Dec 2026 (day 11). Covers: agent loop with tools (6e), cost ledger, prompt caching, token and cost meter, app factory, `/health`, `/v1/ask`, LLM client layer
> (adapters, typed errors, retries, total budget), answer schema (validation, repair-retry, fallback), tests, CI.

---

## 0. Status at a glance

| Part | Status | Where |
|---|---|---|
| App factory, `/health` | ✅ built, **deployed on Render** (https://supportops-yx5z.onrender.com) | `main.py`, `routes/health.py` |
| `/v1/ask` request validation | ✅ built | `routes/ask.py` (`AskRequest`) |
| LLM adapters (Claude, OpenAI) | ✅ built | `llm/anthropic_client.py`, `llm/openai_client.py` |
| Typed errors | ✅ built | `llm/errors.py` |
| Retries + backoff + total time budget | ✅ built | `llm/retry.py` |
| Answer schema: validate, repair once, fall back | ✅ built | `answer.py` |
| Token and cost meter on `/v1/ask` (response + log line) | ✅ built Mon 21 Dec | `costs.py`, `prices.py`, `routes/ask.py` |
| Agent `POST /v1/agent`: search, look up and create tickets | ✅ built Thu 24 Dec, **off by default**, not deployed | `agent/`, `routes/agent.py` |
| Retrieval | 🟡 **stub** (4 hardcoded demo chunks) | `retrieval.py` |
| Auth / tenant from token | ⬜ not built (ADR-0002, proposed) | - |
| Provider fallback (Claude down → OpenAI) | ⬜ not built: one provider per deploy, chosen by settings | - |
| Provider structured-output mode | ⬜ not built: JSON is requested in the prompt | - |
| Docker image + Render deploy | ✅ built (live with Groq `qwen/qwen3.8-27b` since Fri 18 Dec, ADR-0003) | `api/Dockerfile` |
| Streaming `POST /v1/ask/stream` (SSE) + TTFT log | ✅ built Thu 17 Dec, ⚠️ explain-back owed before commit | `stream_answer.py`, `routes/ask.py`, `llm/retry.py` (`stream`) |
| Database (cost ledger, tickets) | ✅ local Postgres; ⬜ not on Render yet | `ledger.py`, `agent/tickets.py`, `migrations/` |

---

## 1. The big picture

```
                         ┌──────────────────────── SupportOps API (FastAPI) ─────────────────────────┐
                         │                                                                          │
  client ── POST /v1/ask ──► ① routes/ask.py         ② retrieval.py        ③ answer.py              │
  {"question": "..."}    │    validate request ──────► get chunks ─────────► build prompt            │
                         │    (AskRequest)            (stub: demo chunks)   call LLM ──────┐         │
                         │                                                  validate JSON  │         │
                         │                                                  repair once    │         │
                         │                                                  or fall back   │         │
                         │                                                                 ▼         │
                         │                                         ④ llm/retry.py  RetryingLLMClient │
                         │                                            total time budget (30 s)       │
                         │                                            with_retries: backoff + jitter │
                         │                                                                 │         │
                         │                                         ⑤ llm/*_client.py  adapter        │
                         │                                            SDK errors → our typed errors  │
                         └─────────────────────────────────────────────────────────────────┼─────────┘
                                                                                           ▼
                                                                          Anthropic or OpenAI API
  client ◄── 200 {"answer", "citations", "confidence", "needs_escalation", "usage"} ◄── (always this shape)
```

**One sentence:** the route validates the question, we attach our own source chunks, the model must answer
in a strict JSON shape that cites only those chunks, and if anything goes wrong the user still gets a
polite, valid answer that is flagged for a human.

---

## 2. Where everything lives

```
supportops/
├── .github/workflows/api.yml     CI: lint, format check, tests on every push/PR
├── docs/
│   ├── flow.md                   ← this file
│   └── adr/                      decisions: 0001 monorepo, 0002 tenant from auth (proposed)
└── api/
    ├── pyproject.toml, uv.lock   dependencies (uv)
    ├── .env.example              env var names only; real keys live in api/.env (gitignored)
    ├── src/supportops_api/
    │   ├── main.py               app factory: create_app(), build_llm_client()
    │   ├── settings.py           typed env settings (provider, keys, models, timeouts)
    │   ├── retrieval.py          Chunk + retrieve()            (stub until week 3)
    │   ├── answer.py             ModelAnswer, AskResponse, prompts, answer_question()
    │   ├── routes/
    │   │   ├── health.py         GET /health  (liveness)
    │   │   └── ask.py            POST /v1/ask (AskRequest, wiring, LLMError fallback)
    │   └── llm/
    │       ├── types.py          LLMClient protocol + LLMResult
    │       ├── errors.py         LLMError and its 4 subclasses
    │       ├── retry.py          with_retries() + RetryingLLMClient
    │       ├── anthropic_client.py   ClaudeClient adapter
    │       └── openai_client.py      OpenAIClient adapter
    └── tests/
        ├── fakes.py              FakeLLMClient (scripted replies) + model_json()
        ├── conftest.py           fixtures: fake_llm, client
        ├── test_health.py
        ├── test_ask.py           request validation, basic answer, LLM failure
        ├── test_answer.py        schema validation, repair, fallback, logging
        └── test_retry.py         backoff, jitter, retry_after, total budget
```

---

## 3. Startup: what happens when the server boots

```
uvicorn starts ──► create_app()                                   main.py
                     │
                     ├─ Settings()                                settings.py
                     │    reads env vars / api/.env
                     │    LLM_PROVIDER=anthropic|openai, API keys (SecretStr), models, timeouts
                     │
                     ├─ build_llm_client(settings)                main.py
                     │    ├─ key missing? ──► RuntimeError: app refuses to start (fail fast)
                     │    ├─ adapter = ClaudeClient(...) or OpenAIClient(...)
                     │    │     SDK's own retries OFF (max_retries=0): we retry in ONE place
                     │    └─ return RetryingLLMClient(adapter, max_attempts=3, total_timeout_s=30)
                     │
                     ├─ app.state.llm_client = that client        one shared client per process
                     │                                            (it holds a connection pool)
                     └─ include routers: /health, /v1/ask
```

**Why an app factory?** Each test calls `create_app(llm_client=FakeLLMClient(...))` and gets a fresh app
with a fake model: no network, no API key, no state shared between tests.

---

## 4. One request, step by step (`POST /v1/ask`)

| # | What happens | Code | If it fails |
|---|---|---|---|
| 1 | FastAPI parses the JSON body into `AskRequest`: `question` is stripped, 1-2000 chars, no extra fields (a client-sent `tenant_id` is rejected) | `routes/ask.py` `AskRequest` | **422**, our code never runs, no tokens spent |
| 2 | FastAPI injects the shared LLM client | `get_llm_client()` (dependency injection) | - |
| 3 | Get the chunks to ground the answer in. These are **our** record of what we send the model | `retrieval.py` `retrieve()` | - (stub) |
| 4 | Build the prompt: sources tagged with IDs + the question; system prompt demands JSON only | `answer.py` `build_prompt()`, `SYSTEM_PROMPT` | - |
| 5 | Call the model through the retry layer | `answer_question()` → `llm.complete()` | see section 5 |
| 6 | Validate the reply: `ModelAnswer.model_validate_json(raw, context={"sent_ids": ...})` | `answer.py` `ModelAnswer` | see section 6 |
| 7 | Build the API response: snippets looked up from **our** chunks, not copied from the model | `answer_question()` | - |
| 8 | Add up tokens and cost of every LLM call made for this question, and log one `ask_finished` line | `costs.py` `add_up_calls()`, `prices.py` | model has no price → `cost_usd: null`, the answer is still sent |
| 9 | FastAPI checks the result against `AskResponseWithUsage` and returns JSON | `response_model=AskResponseWithUsage` | - |

**Example: what goes in and what comes out**

```
Prompt sent to the model (step 4):                 Model reply (step 5):
  Sources:                                           {"answer": "Refunds are accepted within 30 days.",
  [demo_refund#1] Refunds are accepted within 30...   "citations": ["demo_refund#1"],
  [demo_renewal#1] Auto-renewals can be refunded...   "confidence": 0.9,
  [demo_shipping#1] Standard shipping takes 3-5...    "needs_escalation": false}
  [demo_password#1] Reset your password from...
                                                   API response (step 7):
  Question: Can I get a refund after 3 weeks?        {"answer": "Refunds are accepted within 30 days.",
                                                      "citations": [{"source_id": "demo_refund#1",
                                                        "snippet": "Refunds are accepted within 30 days of purchase."}],
                                                      "confidence": 0.9, "needs_escalation": false}
```

---

## 5. Zoom in: the LLM call (steps 5 → provider)

```
answer_question()
   │ llm.complete(system, prompt, max_tokens=512)
   ▼
RetryingLLMClient.complete()                          llm/retry.py
   │ asyncio.timeout(30 s) ── budget runs out ──► LLMTimeoutError
   ▼
with_retries(call, max_attempts=3)                    llm/retry.py
   │ max_attempts < 1 ──► ValueError (caller bug, checked before any call)
   │
   │ attempt 1 ── ok ──────────────────────────────────────────► return LLMResult
   │    │ LLMError
   │    ├─ not retryable (400/401/403/404) ──► raise now
   │    ├─ last attempt ──► raise
   │    ├─ 429 with retry_after > max_delay (8 s) ──► raise now (don't hold the user)
   │    └─ sleep, then attempt 2 ...
   ▼
ClaudeClient / OpenAIClient.complete()                llm/*_client.py
   │ SDK call with timeouts: connect 5 s, read 20 s
   │ translates SDK exceptions into OUR types:
   │   timeout / connection drop → LLMTimeoutError    (retryable)
   │   429                       → LLMRateLimitError  (retryable, carries retry_after)
   │   5xx                       → LLMServerError     (retryable)
   │   400/401/403/404           → LLMClientError     (NOT retryable: same request fails again)
   │   anything else from SDK    → LLMError
   ▼
Anthropic / OpenAI
```

**Backoff math (how long we sleep before retry n = 0, 1, 2...):**
```
cap   = min(max_delay=8 s, base_delay=0.5 s × 2^n)     → 0.5 s, 1 s, 2 s, ... never above 8 s
delay = random(0..cap)                                  "full jitter"
429 with Retry-After: delay = retry_after (if ≤ 8 s)
```
Why jitter: if 1,000 requests fail at once and all retry after exactly 1 s, they hit the recovering
provider together again (thundering herd). Random delays spread them out.

---

## 6. Zoom in: validating the answer (step 6)

```
raw text from model
   │
   ▼
ModelAnswer.model_validate_json(raw, context={"sent_ids": {"demo_refund#1", ...}})
   │
   ├─ is it JSON at all?                       no → error type "json_invalid"
   ├─ exactly these 4 keys? (extra="forbid")   no → "extra_forbidden" / "missing"
   ├─ answer: non-empty string                 no → "string_too_short"
   ├─ confidence: 0 ≤ x ≤ 1                    no → "less_than_equal" / "greater_than_equal"
   ├─ needs_escalation: bool                   no → "bool_parsing"
   └─ citations: every ID in sent_ids?         no → "value_error: unknown citation ids: [...]"
        (field_validator reads info.context;     (also: no context passed → fails closed)
         duplicates removed, order kept)
   │
   ├── all ok ─────────────────────────────────────────────► step 7: AskResponse
   │
   └── ValidationError (one except catches ALL the above)
         │ log: attempt, model, [field, error type] only
         │
         ├─ attempt 1 → REPAIR: same prompt + "Your previous reply was ... It failed validation:
         │              - citations: unknown citation ids ['demo_fake#9'] ... Reply again with ONLY JSON"
         │              → call the model again → validate again
         │
         └─ attempt 2 → FALLBACK (200): "Sorry, I can't answer right now. A support agent will follow up."
                        citations=[], confidence=0.0, needs_escalation=true
```

**Two models, on purpose**

| | `ModelAnswer` | `AskResponse` |
|---|---|---|
| Who fills it | the LLM | our code |
| `citations` | `["demo_refund#1"]` (IDs only) | `[{"source_id", "snippet"}]` |
| Why | IDs are cheap and checkable; copied text costs tokens and can be misquoted | the snippet comes from our chunk store, so it can't be invented |

**Shape vs meaning:** the JSON can be perfectly valid while citing a document we never sent.
Field types check the **shape**; the context validator checks the **meaning**.

---

## 6b. Token and cost meter (added Mon 21 Dec)

```
ask()  with collect_calls() as attempts    filled by RecordingLLMClient (6c)
  │
  ├─► answer_question(...)
  │      attempt 1  800 in / 200 out   ok, but invalid JSON
  │      attempt 2 1100 in / 150 out   ok
  │
  ├─► add_up_attempts(attempts)        each attempt already has its own price
  │      1900 in, 350 out, 2 calls, $0.00292
  │
  ├─► log   ask_finished models=... input_tokens=1900 ... latency_ms=...
  └─► response "usage": {...}
```

| Decision | Why |
|---|---|
| Usage comes from the ledger's attempts (changed Thu 24 Dec) | Response, log and ledger use one list, so they can't disagree. Failed attempts count as calls |
| Price each call separately | Routing and provider fallback can use models with different prices |
| `Decimal`, sent as a JSON string | Floats can't store most decimals exactly |
| Any unknown attempt (failed, or no price) → `null` cost | Zero would look free, and a partial sum would look complete |
| Token counts come from the provider's response | They're what the provider bills, and it works for every provider |

**Limits today:** `/v1/ask/stream` has no usage in its response (the ledger has it). Costs are list prices; the demo
itself runs on Groq's free plan.

## 6c. Cost ledger: `requests` + `llm_calls` (added Tue 22 Dec)

The meter above only counted calls that **returned**. The provider bills every **attempt**. The ledger records each one.

```
route: with collect_calls() as attempts      one list per request (ContextVar, like AsyncLocalStorage)
  │
  ▼
RetryingLLMClient ── retries happen here ──┐
  │                                         │
  ▼                                         │
RecordingLLMClient  every attempt ──────────┴─► attempts.append(CallRecord)
  │   ok        -> tokens + cost from the response
  │   error     -> status=timeout|rate_limited|server_error|client_error, tokens NULL, cost NULL
  │   cancelled -> total budget ran out mid-call: NULL, NOT 0 (the model may have finished and billed)
  ▼
provider adapter

after the answer: record_safely(ledger, RequestRecord, attempts)
  │   /v1/ask:        BackgroundTasks -> runs AFTER the response is sent (adds 0 ms for the user)
  │   /v1/ask/stream: in `finally`, after the last event (the user already has the answer)
  └─► PostgresLedger: ONE transaction: INSERT requests + INSERT llm_calls (n rows)
      fails or >2 s?  log ledger_write_failed error_type=..., the row is lost, the user never waits
```

Database down (explain-back, 22 Dec): before the fix, `/v1/ask` awaited the write, so a
dead database added up to 2 s to every answer. Test:
`test_slow_ledger_does_not_delay_the_ask_response` (drives the ASGI app by hand, because
TestClient waits for background tasks and can't see the order).

Monday's Q1, now visible (real run, Groq, 22 Dec): call 1 returned bad JSON, the repair worked:

```
request_costs: ask | answered | attempts=2 | cost_usd=0.00089280      <- 2.5x one call's cost
llm_calls:     1 ok 194 in / 50 out $0.00035520 ;  2 ok 282 in / 78 out $0.00053760
```

| Decision | Why | Alternative rejected |
|---|---|---|
| Recording sits BELOW retries | Above them it sees 1 call per question and misses every retry | Record in `answer.py`: same blind spot |
| `ContextVar` carries the list | `LLMClient` interface stays unchanged; it's how OpenTelemetry carries trace context | Add a `recorder` arg to every `complete()`: touches every adapter and test |
| NULL = unknown, never 0 | A timeout can still be billed; 0 would make our total lower than the invoice | Estimate tokens: a guess posing as a fact |
| Cost stored per row, at call time | Prices change; last month's rows must keep last month's price | Join prices at query time |
| Totals in a VIEW (`request_costs`) | Totals can't disagree with the rows they come from. `cost_usd` NULL if any attempt unknown; `known_cost_usd` = lower bound | Total columns on `requests` |
| One transaction for both tables | No request without its calls, or calls without their request | Two separate inserts |
| Ledger failure is logged, not raised | Losing a ledger row is bad; losing the customer's answer is worse | Fail the request (right for a billing system of record) |
| Write is `shield`ed in its own task | A user closing the stream mid-write must not cancel the write | Plain `await` (gets cancelled with the request) |
| Missing price: warn ONCE per model | Loud enough to notice, not one line per request (Ajinkya's idea) | Raise (costs the user the answer) |

**Local setup:** `docker compose up -d db` (from `supportops/`), `DATABASE_URL` in `api/.env`, then `uv run alembic upgrade head`
(from `api/`). No `DATABASE_URL` → `NullLedger`, logged once at startup (`ledger_disabled`). Render has no DB yet.

**Limits today:** `tenant_id` is NULL until auth lands (ADR-0002).

## 6d. Prompt caching: cached tokens, priced (added Tue 22 Dec)

```
Request 1 (cold): [ stable prefix: system + tools + policy | question A ]   provider computes + STORES the prefix
Request 2 (warm): [ same prefix ........................... | question B ]   prefix REUSED: cheaper, faster first token
                    └ must match EXACTLY, from the first token ┘

adapter ──► LLMResult(input_tokens = TOTAL, cached_input_tokens, cache_write_input_tokens)
              │
              ├─ OpenAI/Groq: automatic. total = prompt_tokens, cached = prompt_tokens_details.cached_tokens
              └─ Anthropic:   explicit. system block has cache_control: ephemeral (5-min lifetime)
                              API's input_tokens = only the UNCACHED part -> total = input + cache_read + cache_creation
              ▼
cost = uncached x input rate + cached x cache-read rate + written x cache-write rate + output x output rate
ledger: llm_calls.cached_input_tokens, cache_write_input_tokens; request_costs.known_cached_input_tokens
```

| Provider | How you turn it on | Cache read | Cache write | Lifetime | Minimum prefix |
|---|---|---|---|---|---|
| Groq (`openai/gpt-oss-*` only) | Automatic | 50% off | free | ~2 h unused | 128-1,024 tokens by model |
| Claude Haiku 5.5 | `cache_control` on a block (or top-level automatic) | 0.1x input | 1.25x (5 min), 2x (1 h) | 5 min, refreshed on hit | 512 tokens |

| Decision | Why |
|---|---|
| One convention: `input_tokens` = total, cache counts are parts | Providers disagree (Anthropic's `input_tokens` excludes cache); converting in the adapter keeps cost code provider-neutral |
| `None` = not reported, `0` = reported miss | Ollama has no caching; a 0 there would look like "caching broken" on a dashboard |
| No published cache rate → full input price | Upper bound, never an invented discount (Groq's $0.085 is derived from its "50% discount" sentence and labelled so) |
| Mark only the system prompt as cacheable | It's the stable part; the question changes every request |

**Why our live demo shows no cache hits yet:** our prompt is ~200 tokens (below every minimum) and the demo model
`qwen/qwen3.8-27b` isn't on Groq's caching list. The benchmark (`scripts/cache_benchmark.py`) uses a ~2,000-token
policy prefix on `openai/gpt-oss-20b` instead. Tool definitions (agent loop, 23-24 Dec) make the real prefix long.

**Rule for every prompt from now on:** stable first (system, tools, tenant-independent policy), then per-tenant text,
then the user's question. Anything that changes per request at the top (timestamp, request id, tenant name) kills the hit rate.

## 6e. Agent loop: `POST /v1/agent` (added Thu 24 Dec)

```
client ── POST /v1/agent  {"question"}  + Idempotency-Key: <uuid> (optional)
   │
   ▼
routes/agent.py    builds ToolContext: tenant, key, ticket store   (the model never sees these)
   ▼
agent/loop.py  run_agent()                                      whole loop ≤ 60 s
   │
   │  messages = [question]
   │  ┌──────────────────────────────────────────────────────────────────────┐
   └─►│ model turn (Retrying ► Recording ► OpenAI-compatible adapter)        │
      │     ▼                                                                │
      │ decide(reply)      PURE: no I/O                                      │
      │     ├─ text                        ► Finish    ► answer              │
      │     ├─ empty, or tools on turn 5   ► Escalate  ► fallback + human    │
      │     ├─ claims a ticket, none exists ► Escalate ► fallback + human    │
      │     └─ tool calls                  ► RunTools                        │
      │                                         ▼                            │
      │ execute(call)      EFFECTFUL: agent/tools.py, ≤ 5 s each             │
      │     check name ► check arguments ► run ► result or "error: ..."      │
      │     ▼                                                                │
      │ messages += model's request + our result ────── next turn ───────────┘
      ▼
AgentResult ► ledger row (endpoint=agent) + JSON {answer, stop_reason, ticket_id, citations, steps, usage}
```

**Real run (Groq, 24 Dec):** "Can I get a refund 3 weeks after buying?" → `search_kb` → answer citing `[demo_refund#1]`.
2 model calls, 1515 in / 58 out, $0.00144 at list price.

**One ticket per request:**

```
create_ticket ► INSERT ... ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
                  ├─ inserted ► "Created ticket A"
                  └─ conflict ► "This request already has ticket A. No new ticket was created."
```

| Decision | Why |
|---|---|
| `decide()` is pure | Every stop rule is tested without a model or a database |
| Tool errors go back to the model as text | It can fix its arguments or try another way; an exception would end the run |
| On the last turn, tools are not run | Nobody would read the result, and `create_ticket` would still change data |
| The database enforces one ticket, not the prompt | 5 simultaneous creates make 1 ticket (`test_tickets_postgres.py`) |
| `ticket_id` comes from the store | A model can say "I created a ticket" when it didn't |
| Tools run one after another | Predictable order of writes. Cost: slower when a model asks for several searches |

| What goes wrong | What happens | `stop_reason` |
|---|---|---|
| Unknown tool, bad arguments, timeout, crash | Error text to the model; the loop continues | - |
| Model keeps asking for tools | Stops after 5 turns; fallback + human | `max_iterations` |
| Model says "I've created a ticket" but none exists | Its answer is replaced by the fallback; flagged for a human | `false_ticket_claim` |
| Provider down after retries | Fallback; an existing ticket's id is still given | `llm_error` |
| Total time over 60 s | Same | `deadline` |

**Limits today:**
- **Don't enable it publicly before auth.** Anyone holding a ticket id can read that ticket's subject and status.
- Only citations are checked. In a live run the model added its own uncited advice about "error 500", and nothing flagged it.
- The ticket-claim check matches common English wording only. "I've passed this to our team" is not caught.
- `needs_escalation` is only a flag in the response: nothing alerts the support team yet, although the fallback says an agent will follow up.
- Reusing a key for a different question returns the old ticket (ADR-0005).
- The Claude adapter has no tool support yet, so the flag refuses to start with it. It also refuses without `DATABASE_URL`.

---

## 7. Error map: every failure, where it's caught, what the user sees

| What goes wrong | Caught where | User gets | Logged |
|---|---|---|---|
| Bad request body (empty, too long, wrong type, extra field) | FastAPI + `AskRequest` | **422** with details | FastAPI default |
| Provider timeout / 429 / 5xx | adapter → `with_retries` retries → still failing → `ask()` `except LLMError` | **200** fallback, escalated | `llm_call_failed error_type=...` |
| Provider 400/401/403/404 | adapter → raised at once → `ask()` | **200** fallback, escalated | same |
| 429 asking to wait > 8 s | `with_retries` raises at once → `ask()` | **200** fallback, escalated | same |
| Whole call sequence > 30 s | `RetryingLLMClient` → `LLMTimeoutError` → `ask()` | **200** fallback, escalated | same |
| Model reply invalid once | `answer_question()` | **200** real answer (after repair) | `answer_validation_failed attempt=1 ...` |
| Model reply invalid twice | `answer_question()` | **200** fallback, escalated | two `answer_validation_failed` lines |
| Bug in our own code (KeyError etc.) | nobody, on purpose | **500** | stack trace; shows up in error-rate alerts |

Why bugs stay 500: catching everything would hide real bugs behind a polite message.
Catch what you **expect** (providers fail, models misformat); let what you **don't expect** be loud.

---

## 8. Three traces to practise explaining

**A. Happy path:** valid request → 4 chunks → 1 model call → valid JSON → snippet looked up → 200. (1 call)

**B. Made-up citation:** model cites `demo_fake#9` → validator: not in `sent_ids` → log `value_error` →
repair prompt includes the error → model fixes it → 200 with a real citation. (2 calls)

**C. Provider down:** adapter gets 5xx → `LLMServerError` (retryable) → sleep ~0.5 s → retry → 5xx →
sleep ~1 s → retry → 5xx → last attempt, raise → `ask()` catches `LLMError` → 200 fallback, escalated. (3 calls)

---

## 9. Security and privacy rules already in the code

- **API keys:** `SecretStr` (prints as `**********`), loaded from env, `api/.env` is gitignored, pre-commit blocks `.env` files and scans for secrets.
- **No user text in logs:** the route logs only the error type; validation logs only field names and error types, never `input` or `msg` (they can contain the model's text, which can echo PII). A test checks this.
- **Tenant can't be chosen by the client:** `extra="forbid"` rejects a `tenant_id` in the body (ADR-0002: tenant will come from the verified auth token).
- **Citations are checked against our own list,** never against anything the model says it was given.
- **Cost and abuse caps:** question ≤ 2000 chars; `max_tokens=512`; at most 2 model calls per request for validation, each with at most 3 retries inside a 30 s budget.

---

## 10. How it's tested

```
test ──► FakeLLMClient(replies=["not json", model_json()])     tests/fakes.py
             each complete() returns the next scripted reply; records every call
         create_app(llm_client=fake)  →  TestClient.post("/v1/ask", ...)
         assert on: status, body, len(fake.calls), the prompts sent, caplog
```
- No network, no keys, no cost, same result every run. We test **our handling** of every kind of reply;
  whether the model is *good* is a job for evals (later weeks).
- `model_json(confidence=7.5)` builds a valid reply with one field broken.
- `with_retries` takes `sleep` and `rand` as parameters, so retry tests run instantly and check exact delays.
- `test_costs.py`, `test_answer_usage.py`, `test_ask_usage.py`: cost arithmetic, repair calls counted, crash on call 2, unknown price, no question text in the log
- **Written up on day 5 (36 tests; 68 in total now)**:
  - `test_health.py` (1): `/health` returns ok
  - `test_ask.py` (11): 6 bad-request cases → 422, max length ok, basic answer, LLM failure → fallback, bad input never reaches the LLM
  - `test_answer.py` (12): valid reply, repair once, fallback after 2, confidence 7.5, unknown citation (×2),
    repair prompt content, no PII in logs, LLM error, extra key, duplicate citations, validator fails closed
  - `test_retry.py` (12): backoff, jitter, retry_after, non-retryable, total budget, the 2 guard fixes
- `test_agent_scenarios.py` (15): customer stories for the agent with a scripted model: stop reason, human flag, tickets that really exist
- Run: `cd api && uv run pytest -q`

**CI** (`.github/workflows/api.yml`, on every push and PR): `uv sync --locked` (fails if `uv.lock` is stale)
→ `ruff check` → `ruff format --check` → `pytest -q`. Actions are pinned to commit SHAs.

---

## 11. Key decisions and why

| Decision | Alternative | Why we chose this |
|---|---|---|
| Retry in one place (`RetryingLLMClient`), SDK retries off | let the SDK retry too | both on = 3 × 3 = 9 calls and a hidden retry count |
| Total 30 s budget on top of per-call timeouts | per-call timeouts only | worst case would be minutes; a chat user leaves after ~20 s |
| Typed errors, translated in adapters | catch SDK exceptions everywhere | retry logic and routes never import a vendor SDK; swapping providers changes one file |
| One repair attempt, then fallback | retry until valid | a second repair rarely fixes what the first couldn't; each try adds seconds and tokens |
| Model returns citation IDs only | model copies the quote | cheaper, and we can verify IDs; quotes can be misquoted |
| Fallback = 200 + `needs_escalation` | return 500/503 | the user gets an honest answer and a human follow-up instead of an error page |
| Validation logic in `answer.py`, route stays thin | logic inside the route | testable without HTTP; the route only wires things together |

---

## 11b. Streaming: `POST /v1/ask/stream` (added Thu 17 Dec)

```
client ──POST {"question"}──► ask_stream()                         routes/ask.py
            (AskRequest: tenant_id in body → 422, same as /v1/ask)
               │ started_at = clock()   ← TTFT clock starts BEFORE retrieval
               ▼
          retrieve() ──► chunks (OUR sent IDs)
               ▼
          stream_answer()                                          stream_answer.py
               │  llm.stream(plain text + inline [source_id] markers)
               ▼
          RetryingLLMClient.stream()                               llm/retry.py
               │  with_retries(open stream + wait for 1st token)   ← retries ONLY here
               │  after the 1st token: no retries (would glue 2 answers together)
               ▼
          ClaudeClient.stream()  ── async with messages.stream ──► Anthropic (SSE)
               │  text deltas
               ▼
   event: token {text}  ×N      (1st one → ttft_ms)
   event: done  {citations: valid only + OUR snippets, needs_escalation, citation_warning}
   or event: error {message, needs_escalation: true}     ← never both
   + one log line: stream_finished outcome= ttft_ms= total_ms= deltas= chars=
```

| Decision | Why |
|---|---|
| Stream prose, validate citations at the END | tokens are shown before they can be checked: validation becomes an audit; unknown citation → `needs_escalation` + `citation_warning` so the UI marks the answer unverified |
| Retry only before the first token | a retry after tokens were shown would start a different answer |
| `aclosing(...)` at every layer | client disconnect → FastAPI closes the route generator → each layer closes the one below → `async with` closes the provider HTTP stream → generation and billing stop |
| POST, not GET (`EventSource`) | GET would put the question in the URL, which proxies log (PII) |
| FastAPI built-in `EventSourceResponse` | no new dependency; sets `Cache-Control: no-cache` and `X-Accel-Buffering: no` so proxies don't buffer tokens |
| TTFT = request arrival → 1st token event | what the user feels, including retrieval |

---

## 12. Known gaps and what's next

1. **Real LLM on the live demo:** free open-model API (decide + terms briefing Fri 18 Dec); one env var on Render.
2. **Chat page** (Next.js) consuming `/v1/ask/stream` with fetch (cancel + error states).
2a. **Found Fri 18 Dec (live demo):** model self-reported `confidence` isn't calibrated (said 1.0 while escalating "not in the docs"), so it becomes an eval case: confidence must track correctness. Dockerfile hard-codes port 8080; read `$PORT` instead (twelve-factor). Test fixture uses `TestClient` without `with` (new event loop per request): fine with fakes, breaks a shared real HTTP client.
2b. **Streaming gaps:** ledger rows for streams have unknown tokens/cost (adapters don't report stream usage yet); no SSE keep-alive pings tuned; adapters' `stream()` only tested via Docker smoke (no unit test against a mocked HTTP stream).
3. **Provider structured outputs:** turn on each provider's JSON-schema mode in the adapters, so most
   bad-shape replies never happen (Pydantic still validates: bounds and citations aren't enforced by the provider).
4. **Code fences:** a model may wrap JSON in ```` ```json ````; today that costs a repair call.
5. **Real retrieval** (week 3): hybrid BM25 + pgvector, filtered by tenant; replaces the body of `retrieve()`.
6. **Auth + tenant** (ADR-0002); request id and tenant in every log line.
7. **Provider fallback** (Claude down → OpenAI), returning the same `AskResponse`.

---

## 13. Glossary

| Term | Meaning here |
|---|---|
| Adapter | A class that translates one vendor's SDK into our `LLMClient` interface |
| Protocol | Python's version of a TypeScript interface: any class with the right method fits |
| Dependency injection | FastAPI passes the LLM client into the route, so tests can pass a fake |
| Backoff + jitter | Wait longer after each failure, with randomness so clients don't retry in sync |
| Retry-After | Header where the provider says how many seconds to wait |
| Chunk | A small piece of a help document that can be retrieved and cited |
| Citation | The ID of the chunk an answer came from: the proof behind the answer |
| Validation context | Extra data passed into Pydantic validation (here: the IDs we sent) |
| Repair-retry | Re-asking the model with the validation errors so it can fix its reply |
| Fallback | The safe answer returned when we can't produce a valid one |
| Fail closed | When unsure, reject (e.g. no `sent_ids` → treat every citation as invalid) |
