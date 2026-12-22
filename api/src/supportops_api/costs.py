"""Cost of one user question, from the token counts the provider returned.

Flow: answer_question() makes 1 or 2 LLM calls -> each returns an LLMResult
(model, input_tokens, output_tokens) -> add_up_calls() turns that list into ONE
RequestUsage -> returned in the /v1/ask response and logged.

Run the tests from the api/ folder:  uv run pytest tests/test_costs.py
"""

# Decimal = exact decimal numbers, used for money. Floats are approximate:
#   0.1 + 0.2                       -> 0.30000000000000004
#   Decimal("0.1") + Decimal("0.2") -> Decimal("0.3")
# Always build it from a string or an int, never from a float.
# int * Decimal and Decimal / int both work and give a Decimal.
from dataclasses import dataclass
from decimal import Decimal

from supportops_api.llm.types import LLMResult

# Prices are quoted per 1 million tokens. Underscores only make it readable.
TOKENS_PER_PRICE_UNIT = 1_000_000


# @dataclass generates __init__ for us; frozen=True = can't be changed later.
@dataclass(frozen=True)
class ModelPrice:
    """Dollars per 1 million tokens, e.g. $1 input and $5 output.

    The cache rates are optional: None = no published rate, so those tokens are
    charged at the full input price (an upper bound, never an invented discount).
    """

    input_per_million: Decimal
    output_per_million: Decimal
    cached_input_per_million: Decimal | None = None  # reading a cached prefix
    cache_write_per_million: Decimal | None = None  # Anthropic: storing a prefix


@dataclass(frozen=True)
class RequestUsage:
    """Totals for one user question, across all of its LLM calls."""

    input_tokens: int
    output_tokens: int
    # None = at least one call used a model we have no price for. "Unknown" is
    # honest; 0 would look like a free request.
    cost_usd: Decimal | None
    llm_calls: int


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    price: ModelPrice,
    *,
    cached_input_tokens: int = 0,
    cache_write_input_tokens: int = 0,
) -> Decimal:
    """Dollar cost of ONE LLM call.

    input_tokens is the TOTAL input; the cache counts are parts of it, each
    priced at its own rate (see LLMResult):
        uncached x input rate + cached x cache-read rate + written x cache-write rate

    Example, with $1 per million input and $5 per million output:
        2000 input, 300 output -> Decimal("0.0035")
        0 input, 0 output      -> Decimal("0")
    """
    per_token = Decimal(1) / TOKENS_PER_PRICE_UNIT
    # `x or y`: use the cache rate if published, else the full input rate.
    read_rate = price.cached_input_per_million or price.input_per_million
    write_rate = price.cache_write_per_million or price.input_per_million
    uncached = input_tokens - cached_input_tokens - cache_write_input_tokens
    cost_usd = per_token * (
        uncached * price.input_per_million
        + cached_input_tokens * read_rate
        + cache_write_input_tokens * write_rate
        + output_tokens * price.output_per_million
    )
    return cost_usd


def add_up_calls(calls: list[LLMResult], prices: dict[str, ModelPrice]) -> RequestUsage:
    """Totals for one user question that needed one or more LLM calls.

    `prices` maps a model name to its price. Two calls can use DIFFERENT models
    (we can fall back to another provider), so price each call on its own.

    Example, both calls on a $1 / $5 model:
        call 1: 800 input, 200 output
        call 2: 1100 input, 150 output
        -> input_tokens=1900, output_tokens=350,
           cost_usd=Decimal("0.00365"), llm_calls=2
    No calls -> all zeros.
    A model missing from `prices` -> cost_usd=None, but tokens are still counted.
    It must not raise: a missing price is our problem, not the customer's.
    """
    # Running totals. Cost starts as Decimal(0), not 0, so it is still a Decimal
    # when `calls` is empty and the loop never runs.
    total_input = 0
    total_output = 0
    total_cost: Decimal | None = Decimal(0)
    for c in calls:
        total_input += c.input_tokens
        total_output += c.output_tokens
        # Price each call by its own model, then add it to the total.
        price = prices.get(c.model)  # .get() gives None if the model isn't listed
        if price is None or total_cost is None:
            total_cost = None  # one unknown price makes the whole total unknown
        else:
            total_cost += calculate_cost(
                c.input_tokens,
                c.output_tokens,
                price,
                cached_input_tokens=c.cached_input_tokens or 0,
                cache_write_input_tokens=c.cache_write_input_tokens or 0,
            )
    # Return all four totals together, as the signature promises.
    return RequestUsage(
        input_tokens=total_input,
        output_tokens=total_output,
        cost_usd=total_cost,
        llm_calls=len(calls),  # len() = how many items are in the list
    )
