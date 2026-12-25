"""Price arithmetic for LLM calls: tokens x price, in exact decimals.

Flow: RecordingLLMClient (ledger.py) sees every attempt -> calculate_cost()
prices it -> add_up_attempts() (ledger.py) turns the attempts into ONE
RequestUsage -> returned in the response and logged.

Run the tests from the api/ folder:  uv run pytest tests/test_costs.py
"""

# Decimal = exact decimal numbers, used for money. Floats are approximate:
#   0.1 + 0.2                       -> 0.30000000000000004
#   Decimal("0.1") + Decimal("0.2") -> Decimal("0.3")
# Always build it from a string or an int, never from a float.
# int * Decimal and Decimal / int both work and give a Decimal.
from dataclasses import dataclass
from decimal import Decimal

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
    """Totals for one user question, across all of its LLM attempts."""

    # Known tokens only: an attempt that timed out reports none.
    input_tokens: int
    output_tokens: int
    # None = at least one attempt's cost is unknown (it failed, or we have no
    # price for its model). "Unknown" is honest; a partial sum looks complete.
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
