"""Tests for costs.py. Prices here are made up, not real provider prices."""

from decimal import Decimal

from supportops_api.costs import (
    ModelPrice,
    RequestUsage,
    add_up_calls,
    calculate_cost,
)
from supportops_api.llm.types import LLMResult

SMALL = ModelPrice(input_per_million=Decimal(1), output_per_million=Decimal(5))
LARGE = ModelPrice(input_per_million=Decimal(3), output_per_million=Decimal(15))
PRICES = {"small": SMALL, "large": LARGE}


def call(model: str, input_tokens: int, output_tokens: int) -> LLMResult:
    return LLMResult(
        text="{}", model=model, input_tokens=input_tokens, output_tokens=output_tokens
    )


def test_calculate_cost_uses_both_prices() -> None:
    assert calculate_cost(2000, 300, SMALL) == Decimal("0.0035")


def test_calculate_cost_of_zero_tokens_is_zero() -> None:
    assert calculate_cost(0, 0, SMALL) == Decimal(0)


def test_calculate_cost_of_one_token_is_exact_not_rounded_to_zero() -> None:
    cost = calculate_cost(1, 0, SMALL)
    assert isinstance(cost, Decimal)  # not a float
    assert cost == Decimal("0.000001")


def test_add_up_one_call() -> None:
    assert add_up_calls([call("small", 2000, 300)], PRICES) == RequestUsage(
        input_tokens=2000, output_tokens=300, cost_usd=Decimal("0.0035"), llm_calls=1
    )


def test_add_up_includes_the_repair_call() -> None:
    calls = [call("small", 800, 200), call("small", 1100, 150)]
    assert add_up_calls(calls, PRICES) == RequestUsage(
        input_tokens=1900, output_tokens=350, cost_usd=Decimal("0.00365"), llm_calls=2
    )


def test_add_up_prices_each_call_with_its_own_model() -> None:
    # small: 0.001 + 0.0005 = 0.0015; large: 0.003 + 0.0015 = 0.0045
    calls = [call("small", 1000, 100), call("large", 1000, 100)]
    assert add_up_calls(calls, PRICES).cost_usd == Decimal("0.0060")


def test_add_up_no_calls_is_all_zeros() -> None:
    assert add_up_calls([], PRICES) == RequestUsage(
        input_tokens=0, output_tokens=0, cost_usd=Decimal(0), llm_calls=0
    )


def test_add_up_unknown_model_keeps_tokens_and_has_no_cost() -> None:
    calls = [call("small", 1000, 100), call("not-listed", 500, 50)]
    assert add_up_calls(calls, PRICES) == RequestUsage(
        input_tokens=1500, output_tokens=150, cost_usd=None, llm_calls=2
    )


# --- Prompt caching (added Tue 22 Dec) ----------------------------------------
# Convention: input_tokens is the TOTAL input, cached and cache-write tokens are
# PARTS of it. Each part is priced at its own rate.
CACHING = ModelPrice(
    input_per_million=Decimal(1),
    output_per_million=Decimal(5),
    cached_input_per_million=Decimal("0.10"),  # a cache read: 10% of input
    cache_write_per_million=Decimal("1.25"),  # a cache write: 125% of input
)


def test_cached_tokens_are_priced_at_the_cache_read_rate() -> None:
    # 2000 input of which 1500 cached: 500 x $1 + 1500 x $0.10 = 0.0005 + 0.00015
    # plus 100 output x $5 = 0.0005
    cost = calculate_cost(2000, 100, CACHING, cached_input_tokens=1500)
    assert cost == Decimal("0.00115")


def test_cache_writes_are_priced_at_the_write_rate() -> None:
    # 2000 input of which 1500 written to cache: 500 x $1 + 1500 x $1.25
    cost = calculate_cost(2000, 0, CACHING, cache_write_input_tokens=1500)
    assert cost == Decimal("0.002375")


def test_unknown_cache_rate_charges_full_input_price() -> None:
    """No published cache rate -> price cached tokens as normal input: an upper
    bound, never an invented discount."""
    assert calculate_cost(2000, 0, SMALL, cached_input_tokens=1500) == calculate_cost(
        2000, 0, SMALL
    )
