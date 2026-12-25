# Design doc 0001: Streaming answers — SSE vs WebSockets; Render vs Fargate, now vs later

> Author: Ajinkya · Status: draft · Date: Fri 18 Dec 2026 · Target: 1–2 pages
>
> **How a staff written exercise is read (delete this box when done):** the reviewer skims
> section 1 and section 6 first. If the decision and the "when this is wrong" are clear in
> 60 seconds, they read the rest for judgement: did you name the real constraint, compare
> honest alternatives, quote numbers, and say what you'd revisit? Short sentences. Tables
> beat prose. Every claim either has a number or says "unmeasured".
>
> Each section has a prompt (the `>` lines) and one example sentence in *italics* showing
> the tone. Replace both with your own words.

## Facts you can use (measured or sourced; do not invent others)

| Fact | Value | Source |
|---|---|---|
| Warm TTFT, client-side (Pune → Render → Groq) | ~285 ms first token, ~333 ms total, ~134 ms headers | `client_ttft.py`, Thu/Fri runs |
| Server-side TTFT (qwen3.8-27b on Groq) | ~95 ms | `stream_finished` log line |
| Cold start (Render free, after idle sleep) | ~33 s | measured once |
| Render free tier | 0.1 CPU, 512 MB, sleeps when idle | Render pricing page |
| Groq free plan | 10 RPM, 100 RPD, 8K TPM, no card | Groq limits page (screenshot) |
| Image size | 467 MB | `docker images` |
| Stream behaviour already built | retry only before first token; `aclosing` closes upstream on disconnect; citations audited at end | `docs/flow.md` §11b |

---

## 1. Decision (3–4 lines)

> What did we choose, for what, and the one reason? Both decisions in one paragraph.

*Example tone: "We stream answers over SSE on a single POST endpoint, because traffic is
one-way server→client and SSE rides plain HTTP through every proxy..."*

we chose sse for streaming so that user experience and the one server client with retries
fallback all could get handle.
can you help me understand what is proxy means and what is it role ?

## 2. Context and constraints

> What is the user experience problem (why stream at all)? What constraints shape this:
> budget (₹0 now), team size (1), traffic (demo, ~tens of requests/day), provider limits,
> the fact that a hiring manager clicks the link cold.
we chose streaming experience as we have observed in other chat user get experience like they 
are getting live feed and as per budget we chose model which can sent events to client as per
our requirement that was sufficient as per 100 req and limits. the first load might take 30 sec
but later it can get improve as per cold and warm TTFT 

## 3. Options — transport

> Table: SSE vs WebSockets (add long-polling or "no streaming" as a baseline if you like).
> Rows to consider: direction of data, works through proxies/CDNs, reconnect story,
> auth (headers vs query string), load balancer / connection cost, client code, testing.

| | SSE | WebSockets | (baseline) |
|---|---|---|---|
| server sent events user for showing straming | live real time voice video like | | |
| one way  | both way
| need to reconnect | always open

## 4. Options — hosting, now vs later

> Table: Render free vs AWS Fargate (behind an ALB). Rows: cost per month, cold start,
> ops effort, scaling, observability, private networking to a DB, how long-lived
> streaming connections behave (idle timeouts), what triggers the move.

i am only writing basic things but AWS something new for me so help me with that
| | Render free (now) | Fargate + ALB (later) |
|---|---|---|
| one command deploy | needs some config | 
| 0 cost | need some money
| temp demo works fine | long term scale for actual project

## 5. Failure modes and how the design handles them

> At least 4. For each: what happens, what the user sees, what we do.
> Think: provider error before first token; error mid-stream; client disconnects;
> proxy buffers the stream; cold start; rate limit (10 RPM) hit during a demo.

cold start 10 req per minute 100 req per day
if any 429 comes answer streaming tries to resolve with model
if rate limit happens and 3 retries end handles fallback and return user firendly msg
retries happens before first token so user do not get 2 answers
mid stream disconnect we close the connection


*Example tone: "Provider 429 before the first token → retried with backoff inside the
TTFT budget; user sees a slightly later first token, not an error."*

## 6. When this decision is wrong (revisit triggers)

> Concrete, measurable triggers. E.g. a need for client→server messages mid-answer
> (agent approval, cancel), p95 TTFT over X, cold starts in real user sessions, Groq
> limits hit, a paying user.

not sure you guide

## 7. Open questions / not measured yet

> Be honest: what don't we know? (p95 TTFT under load? behaviour of Render's proxy on a
> 60 s stream? confidence calibration?)
what is p95 p50 and p99 and why there is lot of discussion around this
