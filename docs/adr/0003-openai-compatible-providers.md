# ADR-0003: Reach Groq and Ollama through the OpenAI adapter (configurable base URL)

- Status: accepted (Fri 18 Dec 2026)
- Deciders: Ajinkya (Claude drafted)

## Context

The demo must be live and free to run. Hosting is on Render's free tier (no card), so the model must also be free:
- **Local dev and evals:** Ollama on the laptop (M2, 8 GB RAM -> models of 4B parameters or fewer). Free and offline.
- **Live demo:** Ollama can't run on Render free (512 MB RAM), so the hosted demo needs a free hosted API.

Both Ollama and Groq expose an **OpenAI-compatible** chat-completions API. We already have `OpenAIClient`.

## Decision

1. Add one setting, `OPENAI_BASE_URL`, passed to `AsyncOpenAI(base_url=...)`. `LLM_PROVIDER=openai` plus that URL
   targets Groq (`https://api.groq.com/openai/v1`) or Ollama (`http://localhost:11434/v1`). No new adapter class.
2. Hosted demo provider: **Groq free plan**, chosen against the Gemini API free tier on data terms:
   - Groq Services Agreement §4.2: Groq may not train or fine-tune on inputs/outputs without permission. No free-tier carve-out found.
   - Inference content isn't retained by default. Logs are kept up to 30 days only for troubleshooting or abuse investigation;
     **Zero Data Retention is enabled** on our account, so even those logs are off.
   - The Gemini free tier may use prompts to improve products, with human review, so it was rejected for user-typed input.
3. Keep the Anthropic and OpenAI adapters unchanged. Switching provider stays a configuration change.

## Consequences

- One code path (OpenAIClient) serves OpenAI, Groq and Ollama: fewer adapters to test.
- "Compatible" is not identical. Groq returns 400 on `logprobs`, `logit_bias`, `n>1`, and Ollama ignores some fields.
  We send none of these today. **Rule:** reuse until a provider actually diverges, then subclass it.
- Free-plan limits (Dec 2026): about 10 requests/min, 100 requests/day, 8K tokens/min per model. Over the limit returns 429,
  which the existing retry and fallback paths already handle honestly.
  A busy day (e.g. a LinkedIn post) can exhaust it; a per-IP rate limit comes later.
- **No payment card on the Groq account**, so it can't be charged. Upgrading to a paid plan would need a card and an explicit decision.
- Data rule for the demo: public data only (open-source docs as tenants), plus a "don't enter personal information" banner in the UI.
- Model choice is made by a small eval (same questions, clean JSON + valid citations), not by guessing.

## Alternatives

| Option | Why not (now) |
|---|---|
| A dedicated adapter class per provider | duplicate code for differences that don't exist yet |
| Gemini API free tier | trains on inputs, human review |
| Small paid Anthropic credit | most reliable, but the requirement is zero cost; still one config change away |
| Ollama on a VPS | costs money; free hosts don't have the RAM |
