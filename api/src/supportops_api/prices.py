"""List prices per model, in dollars per 1 million tokens.

Prices change: update the date and the source when you edit a row. A model that
isn't listed gets cost = None ("unknown"), never a guess and never an error.
"""

from decimal import Decimal

from supportops_api.costs import ModelPrice

# Key = the model name the provider returns in its response.
MODEL_PRICES: dict[str, ModelPrice] = {
    # https://console.groq.com/docs/models (checked 21 Dec 2026). The demo runs
    # on Groq's free plan, so this is what it WOULD cost, not what we pay.
    "qwen/qwen3.8-27b": ModelPrice(
        input_per_million=Decimal("0.80"), output_per_million=Decimal("4.00")
    ),
    # https://platform.claude.com/docs/en/about-claude/pricing (checked 21 Dec
    # 2026). This rate is for prompts up to 100,000 tokens; ours are far smaller.
    # Cache rates from the same page (checked 22 Dec 2026): a cache read is
    # 0.1x input, a 5-minute cache write is 1.25x input.
    "claude-haiku-5-5": ModelPrice(
        input_per_million=Decimal("0.10"),
        output_per_million=Decimal("0.50"),
        cached_input_per_million=Decimal("0.01"),
        cache_write_per_million=Decimal("0.125"),
    ),
    # https://console.groq.com/docs/models (checked 22 Dec 2026). Supports Groq's
    # automatic prompt caching (https://console.groq.com/docs/prompt-caching);
    # Groq states "a 50% discount for cached input tokens" but lists no dollar
    # figure, so $0.085 is derived from that sentence. Used by the cache benchmark.
    "openai/gpt-oss-20b": ModelPrice(
        input_per_million=Decimal("0.17"),
        output_per_million=Decimal("0.36"),
        cached_input_per_million=Decimal("0.085"),
    ),
}
