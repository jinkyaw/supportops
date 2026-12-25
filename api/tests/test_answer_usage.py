"""add_up_attempts: one question's totals, from the ledger's attempts."""

from decimal import Decimal

from supportops_api.costs import RequestUsage
from supportops_api.ledger import CallRecord, add_up_attempts


def attempt(
    input_tokens: int | None, output_tokens: int | None, cost: str | None
) -> CallRecord:
    return CallRecord(
        attempt=1,
        model="any",
        status="ok" if input_tokens is not None else "timeout",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=None,
        cache_write_input_tokens=None,
        cost_usd=Decimal(cost) if cost else None,
        latency_ms=1,
    )


def test_attempts_are_summed_with_their_own_stored_cost() -> None:
    attempts = [attempt(800, 200, "0.0018"), attempt(1100, 150, "0.00555")]
    assert add_up_attempts(attempts) == RequestUsage(
        input_tokens=1900, output_tokens=350, cost_usd=Decimal("0.00735"), llm_calls=2
    )


def test_no_attempts_is_all_zeros() -> None:
    assert add_up_attempts([]) == RequestUsage(
        input_tokens=0, output_tokens=0, cost_usd=Decimal(0), llm_calls=0
    )


def test_one_unknown_attempt_makes_the_total_cost_unknown() -> None:
    attempts = [attempt(800, 200, "0.0018"), attempt(None, None, None)]
    assert add_up_attempts(attempts) == RequestUsage(
        input_tokens=800, output_tokens=200, cost_usd=None, llm_calls=2
    )
