# Design 0002: token and cost meter per request

Status: draft, Mon 21 Dec 2026. Rough lines are fine. "Not sure" is a valid answer. 15 minutes, stop at 09:20.

## 1. Why per token
<!-- One sentence: why do providers charge per token, not per word? -->
English word or word is not something we can make changes on.
we can not build neural networks around this numbers are the one
we store in with the help of neural networks we can map it,
and on the basis of token we can charge


## 2. The `requests` table
<!-- Fill in the type column. Add or remove rows if you disagree.
     Think: what type should money be, and what goes wrong with a float? -->

| Column | Type | Why we need it |
|---|---|---|
| id |  bigint | to track |
| created_at | timestamp | to know when this is created |
| tenant | int | multi tenant support  |
| model | varchar | small model vs large model |
| input_tokens | int | how much tokens it took |
| output_tokens | int | how much tokens it took |
| cost | int | how much it cost |
| latency | not sure | to measure performance |

<!-- We have no login/auth yet (ADR-0002). What do we put in `tenant` today? -->


## 3. Where the row is written
<!-- The flow today:
       POST /v1/ask -> retrieve() -> answer_question() -> [LLM call 1] -> valid?
                                                            no -> [LLM call 2: repair]
                                                       -> AskResponse -> user
     At which point do you save the row, and in which file? -->

row should be written in after first llm call


## 4. If saving the row fails
<!-- Database is down. Does the user still get their answer? What do we do about the lost row? -->

ideally no otherwise not point of tracking things


## 5. One question, several LLM calls
<!-- The first reply was invalid, so we called the LLM again. We paid for both.
     One row or two? What are the token counts and the cost? -->

according to our design i dont think we are maintaning invalid llm, calls correct me i am wrong


---

## Decision after review (Mon 21 Dec, Claude's write-up of what we agreed)

- **One row per question,** totals across all LLM calls, saved once at the end. Not after the first call: that misses the repair.
- **If saving fails, the user still gets the answer.** The `ask_finished` log line has the numbers, so the row can be recovered.
- **Fallbacks and errors are recorded too,** because we paid for those calls.
- **Built today:** cost per call, totals, usage in the response, log line. **Next:** the table.

| Column | Type | Why |
|---|---|---|
| id | bigint | unique row |
| created_at | timestamptz | cost per day, no time zone doubt |
| tenant_id | text | cost per customer; set by our server (`demo` until auth exists), never by the client |
| model | text | explains the price; with several models, the ones used |
| input_tokens, output_tokens | int | what the provider bills |
| cost_usd | numeric(12,8), nullable | exact money; null = price unknown |
| llm_calls | int | more than 1 means repairs, which cost money |
| latency_ms | int | what the user waited |
| outcome | text | answered / fallback / error |
