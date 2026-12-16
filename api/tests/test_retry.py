"""Spec for with_retries. These fail until Ajinkya writes the function body.

Fakes make it instant and deterministic:
- `sleep` records the delays instead of waiting.
- `rand` returns a fixed number instead of random jitter.
"""

import pytest

from supportops_api.llm.errors import (
    LLMClientError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from supportops_api.llm.retry import with_retries


class Flaky:
    """Callable that raises the given errors in order, then returns "ok"."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleep() -> RecordingSleep:
    return RecordingSleep()


def always(value: float):
    return lambda: value


async def test_success_first_try_does_not_sleep(sleep) -> None:
    call = Flaky()

    assert await with_retries(call, sleep=sleep) == "ok"
    assert call.calls == 1
    assert sleep.delays == []


@pytest.mark.parametrize(
    "error",
    [LLMRateLimitError("429"), LLMServerError("503"), LLMTimeoutError("timeout")],
    ids=["429", "5xx", "timeout"],
)
async def test_retries_retryable_errors_then_succeeds(sleep, error) -> None:
    call = Flaky(error)

    assert await with_retries(call, sleep=sleep, rand=always(1.0)) == "ok"
    assert call.calls == 2
    assert len(sleep.delays) == 1


async def test_does_not_retry_client_errors(sleep) -> None:
    call = Flaky(LLMClientError("400 bad request"))

    with pytest.raises(LLMClientError):
        await with_retries(call, sleep=sleep)
    assert call.calls == 1
    assert sleep.delays == []


async def test_gives_up_after_max_attempts_and_raises_last_error(sleep) -> None:
    call = Flaky(LLMServerError("1"), LLMServerError("2"), LLMServerError("3"))

    with pytest.raises(LLMServerError, match="3"):
        await with_retries(call, max_attempts=3, sleep=sleep, rand=always(1.0))
    assert call.calls == 3
    assert len(sleep.delays) == 2  # no sleep after the final failure


async def test_backoff_doubles_and_is_capped(sleep) -> None:
    call = Flaky(*[LLMServerError("x") for _ in range(5)])

    await with_retries(
        call,
        max_attempts=6,
        base_delay=0.5,
        max_delay=4.0,
        sleep=sleep,
        rand=always(1.0),
    )
    assert sleep.delays == [0.5, 1.0, 2.0, 4.0, 4.0]


async def test_full_jitter_scales_delay(sleep) -> None:
    call = Flaky(LLMServerError("x"), LLMServerError("x"))

    await with_retries(call, base_delay=0.5, sleep=sleep, rand=always(0.5))
    assert sleep.delays == [0.25, 0.5]


async def test_honours_retry_after_from_rate_limit(sleep) -> None:
    call = Flaky(LLMRateLimitError("429", retry_after=3.0))

    await with_retries(call, sleep=sleep, rand=always(1.0))
    assert sleep.delays == [3.0]


# --- Review round 1 (Tue 15 Dec): Ajinkya refactors with_retries to pass these.


async def test_rejects_max_attempts_below_one(sleep) -> None:
    call = Flaky()

    with pytest.raises(ValueError):
        await with_retries(call, max_attempts=0, sleep=sleep)
    assert call.calls == 0  # caller bug caught before any work is done


async def test_gives_up_when_retry_after_exceeds_max_delay(sleep) -> None:
    call = Flaky(LLMRateLimitError("429", retry_after=120.0))

    with pytest.raises(LLMRateLimitError):
        await with_retries(call, max_delay=8.0, sleep=sleep)
    assert call.calls == 1
    assert sleep.delays == []  # don't hold the user's request for 2 minutes


# --- Total time budget for the whole retry sequence (RetryingLLMClient).


async def test_retrying_client_enforces_total_budget() -> None:
    import asyncio

    from supportops_api.llm.retry import RetryingLLMClient

    class Slow:
        async def complete(self, *, system: str, prompt: str, max_tokens: int):
            await asyncio.sleep(1)

    client = RetryingLLMClient(Slow(), total_timeout_s=0.01)

    with pytest.raises(LLMTimeoutError):
        await client.complete(system="s", prompt="p", max_tokens=1)
