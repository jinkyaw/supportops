"""Prompt-caching benchmark: cached tokens, latency and cost, cold vs warm.

Reproduces the README numbers (CLAUDE.md: every README number comes from a script).

    uv run python scripts/cache_benchmark.py            # from api/, uses api/.env
    uv run python scripts/cache_benchmark.py --n 6 --pause 17 --model openai/gpt-oss-20b

What it does:
    COLD: N requests whose system prompt STARTS with a unique run id, so no two
          share a prefix -> the provider can't reuse anything (cache miss).
    WARM: 1 priming request, then N requests with the SAME ~2,000-token system
          prompt and a different question each -> the prefix is reused (hit).
    Same questions, same model, same max_tokens in both, so the only variable
    is whether the prefix repeats.

It calls our real OpenAIClient adapter (the code path production uses), so the
cached_tokens parsing is tested against a live provider too. Groq caches only on
openai/gpt-oss-* models (https://console.groq.com/docs/prompt-caching), hence
the default model. Writes benchmarks/cache_benchmark.json and prints a table.
"""

import argparse
import asyncio
import json
import statistics
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from supportops_api.ledger import call_cost
from supportops_api.llm.openai_client import OpenAIClient
from supportops_api.llm.retry import RetryingLLMClient
from supportops_api.llm.types import LLMResult
from supportops_api.settings import Settings

OUT = Path(__file__).resolve().parent.parent / "benchmarks" / "cache_benchmark.json"

# A realistic stable prefix: a support policy handbook (~2,000 tokens). In the
# product this is the system prompt + tool definitions + tenant policy summary.
TOPICS = [
    (
        "Refunds",
        "Refunds are accepted within 30 days of purchase with proof of payment",
    ),
    ("Renewals", "Auto-renewals can be refunded within 14 days of the renewal date"),
    ("Shipping", "Standard shipping takes 3-5 business days; express takes 1-2"),
    ("Returns", "Items must be unused and in original packaging to be returned"),
    ("Warranty", "Hardware carries a 12-month limited warranty against defects"),
    ("Accounts", "Account owners can add up to 10 seats on the Team plan"),
    ("Billing", "Invoices are issued on the 1st of each month in the account currency"),
    ("Security", "Agents never ask for passwords, full card numbers or one-time codes"),
]
RULES = [
    "Answer only from this policy; if it is silent, say so and escalate.",
    "Quote the section name you used so the customer can verify it.",
    "Never promise exceptions; offer to escalate to a human agent instead.",
    "Keep answers under 80 words and use plain language.",
    "If the customer is upset, acknowledge it once, then give the facts.",
]


def build_policy_prompt() -> str:
    lines = ["You are a customer-support assistant for an online store.", ""]
    for section, (topic, fact) in enumerate(TOPICS * 2, start=1):
        lines.append(f"Section {section}: {topic}.")
        lines.append(f"  Policy: {fact}.")
        for rule in RULES:
            lines.append(f"  Rule {section}.{RULES.index(rule) + 1}: {rule}")
    return "\n".join(lines)


QUESTIONS = [
    "Can I get a refund after 20 days?",
    "How long does express shipping take?",
    "My renewal charged me yesterday, can I undo it?",
    "Is my keyboard still under warranty after 10 months?",
    "How many seats can I add on the Team plan?",
    "When are invoices sent?",
    "Can I return an opened item?",
    "Will an agent ask me for my password?",
    "What happens if the policy doesn't cover my issue?",
    "Can you make an exception to the 30-day rule for me?",
]


async def one(
    llm: RetryingLLMClient, system: str, question: str, max_tokens: int
) -> dict:
    started = time.perf_counter()
    result: LLMResult = await llm.complete(
        system=system, prompt=question, max_tokens=max_tokens
    )
    latency_ms = (time.perf_counter() - started) * 1000
    cost = call_cost(
        result.model,
        result.input_tokens,
        result.output_tokens,
        result.cached_input_tokens,
    )
    return {
        "input_tokens": result.input_tokens,
        "cached_input_tokens": result.cached_input_tokens,
        "output_tokens": result.output_tokens,
        "latency_ms": round(latency_ms),
        "cost_usd": str(cost) if cost is not None else None,
        "model": result.model,
    }


def summarise(rows: list[dict]) -> dict:
    cached = [r["cached_input_tokens"] or 0 for r in rows]
    inputs = [r["input_tokens"] for r in rows]
    costs = [Decimal(r["cost_usd"]) for r in rows if r["cost_usd"] is not None]
    return {
        "requests": len(rows),
        "avg_input_tokens": round(statistics.mean(inputs)),
        "avg_cached_tokens": round(statistics.mean(cached)),
        "cached_share": round(sum(cached) / sum(inputs), 3) if sum(inputs) else 0,
        "p50_latency_ms": round(statistics.median(r["latency_ms"] for r in rows)),
        "avg_cost_usd": str(sum(costs) / len(costs))
        if len(costs) == len(rows)
        else None,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=6, help="requests per condition")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument(
        "--max-tokens", type=int, default=64, help="small: we measure the prompt side"
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=17.0,
        help="seconds between requests (Groq free plan: 8,000 tokens/min)",
    )
    args = parser.parse_args()

    settings = Settings()
    if settings.openai_api_key is None:
        raise SystemExit(
            "OPENAI_API_KEY is not set (api/.env): this script uses the OpenAI-compatible adapter"
        )
    adapter = OpenAIClient(
        api_key=settings.openai_api_key.get_secret_value(),
        model=args.model,
        base_url=settings.openai_base_url,
        connect_timeout=settings.llm_connect_timeout_s,
        read_timeout=settings.llm_read_timeout_s,
    )
    llm = RetryingLLMClient(adapter, max_attempts=4, total_timeout_s=60)
    policy = build_policy_prompt()
    questions = [QUESTIONS[i % len(QUESTIONS)] for i in range(args.n)]

    cold: list[dict] = []
    for q in questions:
        # The unique id goes FIRST: it changes the very first tokens, so nothing
        # after it can match a stored prefix. (Put it last and the cache would hit.)
        cold.append(
            await one(llm, f"Run id: {uuid.uuid4()}\n{policy}", q, args.max_tokens)
        )
        await asyncio.sleep(args.pause)

    priming = await one(llm, policy, "Hello", args.max_tokens)  # stores the prefix
    await asyncio.sleep(args.pause)
    warm: list[dict] = []
    for q in questions:
        warm.append(await one(llm, policy, q, args.max_tokens))
        await asyncio.sleep(args.pause)

    report = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": args.model,
        "base_url": settings.openai_base_url,
        "max_tokens": args.max_tokens,
        "cold": summarise(cold),
        "warm": summarise(warm),
        "priming": priming,
        "rows": {"cold": cold, "warm": warm},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")

    c, w = report["cold"], report["warm"]
    print(
        f"model={args.model} n={args.n} max_tokens={args.max_tokens}  ->  {OUT.name}\n"
    )
    print("| | cold (unique prefix) | warm (same prefix) |")
    print("|---|---|---|")
    for key in [
        "avg_input_tokens",
        "avg_cached_tokens",
        "cached_share",
        "p50_latency_ms",
        "avg_cost_usd",
    ]:
        print(f"| {key} | {c[key]} | {w[key]} |")


if __name__ == "__main__":
    asyncio.run(main())
