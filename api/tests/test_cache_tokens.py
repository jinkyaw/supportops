"""Prompt caching: each provider's usage converted to OUR convention, and priced.

Convention (llm/types.py LLMResult): input_tokens is the TOTAL input; cached and
cache-write tokens are parts of it. Providers disagree, so each adapter converts.
SimpleNamespace stands in for the SDK's usage object (attribute access, no network).

Run:  uv run pytest tests/test_cache_tokens.py -q
"""

from decimal import Decimal
from types import SimpleNamespace as NS

from supportops_api.ledger import call_cost
from supportops_api.llm.anthropic_client import cacheable_system, input_token_parts
from supportops_api.llm.openai_client import cached_tokens


def test_openai_groq_cached_tokens_are_a_part_of_prompt_tokens() -> None:
    usage = NS(prompt_tokens=4641, prompt_tokens_details=NS(cached_tokens=4608))
    assert cached_tokens(usage) == 4608


def test_openai_reported_zero_is_a_miss_not_unknown() -> None:
    assert cached_tokens(NS(prompt_tokens_details=NS(cached_tokens=0))) == 0


def test_ollama_without_details_is_unknown() -> None:
    assert cached_tokens(NS(prompt_tokens=200, prompt_tokens_details=None)) is None
    assert cached_tokens(NS(prompt_tokens=200)) is None  # field missing entirely


def test_anthropic_input_tokens_is_only_the_uncached_part() -> None:
    """Anthropic: input_tokens = tokens AFTER the last cache breakpoint. Our total
    must add the cache reads and writes back, or cost would be undercounted."""
    usage = NS(
        input_tokens=50, cache_read_input_tokens=1800, cache_creation_input_tokens=0
    )
    assert input_token_parts(usage) == (1850, 1800, 0)


def test_anthropic_cache_fields_missing_means_unknown() -> None:
    assert input_token_parts(NS(input_tokens=120)) == (120, None, None)


def test_system_prompt_is_marked_as_the_cacheable_prefix() -> None:
    [block] = cacheable_system("You are a support assistant.")
    assert block["cache_control"] == {"type": "ephemeral"}


def test_haiku_cache_hit_costs_a_tenth_on_the_cached_part() -> None:
    # 2000 total, 1800 read from cache, 100 output (claude-haiku-5-5 prices):
    # 200 x $0.10/1M + 1800 x $0.01/1M + 100 x $0.50/1M = 0.00002 + 0.000018 + 0.00005
    assert call_cost("claude-haiku-5-5", 2000, 100, 1800, 0) == Decimal("0.000088")
    # Same call without caching: 2000 x $0.10/1M + 100 x $0.50/1M
    assert call_cost("claude-haiku-5-5", 2000, 100) == Decimal("0.00025")
