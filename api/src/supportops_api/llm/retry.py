"""Retries with exponential backoff and full jitter.

    attempt 1 ──fail(retryable)──► sleep ~0.5s ──► attempt 2 ──fail──► sleep ~1s
      ──► attempt 3 ──fail──► give up, raise the last error

    delay before retry n (n = 0, 1, 2...):
        cap      = min(max_delay, base_delay * 2**n)    exponential, capped
        delay    = rand() * cap                         full jitter: 0..cap
        if the error is LLMRateLimitError with retry_after: delay = retry_after

Why jitter: if 1,000 requests fail at the same moment and all retry after
exactly 1s, they hit the recovering provider at the same moment again
(thundering herd). Random delays spread them out. (AWS Architecture Blog,
"Exponential Backoff and Jitter".)

Why sleep and rand are parameters: tests pass fakes, so they run instantly and
can assert the exact delays. asyncio.sleep (not time.sleep) so the event loop
serves other requests while we wait.
"""

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable

# aclosing(gen): `async with aclosing(gen)` guarantees gen.aclose() runs when
# the block exits, so an inner stream is closed even if WE are closed early.
from contextlib import aclosing

from supportops_api.llm.errors import LLMError, LLMRateLimitError, LLMTimeoutError
from supportops_api.llm.types import LLMClient, LLMResult, Message, ToolSpec


async def with_retries[T](
    call: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rand: Callable[[], float] = random.random,
) -> T:
    """Await call(); on a retryable LLMError, back off and try again.

    - Success: return the result.
    - Non-retryable error (error.retryable is False): raise it immediately.
    - Retryable error on the last attempt: raise it.

    Steps:
      1. Loop over attempt numbers 0 .. max_attempts - 1.
      2. Inside: try to `return await call()`.
      3. except LLMError as error:
         a. If the error isn't retryable, or this was the last attempt: raise.
         b. Compute the delay (formula in the module docstring above).
         c. If the error is an LLMRateLimitError with a retry_after, use that
            instead.
         d. `await sleep(delay)`, then let the loop continue.
    """
    # FIX 1 - guard clause: validate arguments BEFORE doing any work.
    # Why: max_attempts=0 is a caller bug (bad config). Without this check,
    # range(0) never loops, call() never runs, and we fall through to a
    # confusing error at the bottom. Failing fast here, with ValueError
    # (the standard "bad argument" error), tells the caller exactly what
    # they did wrong, and the test asserts call() ran 0 times.
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

    for attempt in range(max_attempts):
        try:
            return await call()
        except LLMError as error:
            if not error.retryable or attempt == max_attempts - 1:
                raise
            cap = min(max_delay, base_delay * 2**attempt)
            delay = rand() * cap
            if isinstance(error, LLMRateLimitError) and error.retry_after is not None:
                # FIX 2 - respect the server, but protect the user.
                # Retry-After is the provider saying "don't come back for N
                # seconds". If N is longer than we're willing to wait
                # (max_delay), retrying sooner would be ignored (or punished),
                # and sleeping N would hold the user's HTTP request open for
                # minutes. So we give up now: bare `raise` re-raises the
                # current LLMRateLimitError unchanged (same type, message and
                # retry_after), so the caller (e.g. provider fallback to
                # OpenAI) can decide what to do next.
                if error.retry_after > max_delay:
                    raise
                delay = error.retry_after
            await sleep(delay)

    # Unreachable: the guard above guarantees at least one attempt, and the
    # last attempt either returns or raises. This line exists only so the
    # type checker sees that the function never ends without returning T.
    raise AssertionError("unreachable")


class RetryingLLMClient:
    """Decorator pattern: wraps any LLMClient and adds retries, with the same
    interface. The route can't tell whether it got a raw adapter or this.

    total_timeout_s caps the WHOLE sequence (all attempts + sleeps). Without it
    the worst case is attempts x read timeout + sleeps (3 x 60 s = 3+ minutes),
    far longer than a chat user waits. Per-attempt timeouts bound one call;
    this bounds what the user experiences.
    """

    def __init__(
        self,
        inner: LLMClient,
        *,
        max_attempts: int = 3,
        total_timeout_s: float = 30.0,
        # Injectable so tests don't really wait (same idea as with_retries).
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._inner = inner
        self._max_attempts = max_attempts
        self._total_timeout_s = total_timeout_s
        self._sleep = sleep

    async def _within_budget(
        self, call: Callable[[], Awaitable[LLMResult]]
    ) -> LLMResult:
        """Retry `call`, but never for longer than the total budget."""
        try:
            # asyncio.timeout (Python 3.11+) cancels whatever is running inside,
            # a model call or a backoff sleep, when the budget runs out.
            async with asyncio.timeout(self._total_timeout_s):
                return await with_retries(
                    call, max_attempts=self._max_attempts, sleep=self._sleep
                )
        except TimeoutError as exc:
            # Translate to our typed error so the route's fallback handles it.
            raise LLMTimeoutError(
                f"LLM call exceeded total budget of {self._total_timeout_s}s"
            ) from exc

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        return await self._within_budget(
            lambda: self._inner.complete(
                system=system, prompt=prompt, max_tokens=max_tokens
            )
        )

    async def complete_with_tools(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int,
    ) -> LLMResult:
        # Safe to retry: the model only ASKS for tools here. Nothing has run yet.
        return await self._within_budget(
            lambda: self._inner.complete_with_tools(  # type: ignore[attr-defined]
                system=system, messages=messages, tools=tools, max_tokens=max_tokens
            )
        )

    async def stream(
        self, *, system: str, prompt: str, max_tokens: int
    ) -> AsyncIterator[str]:
        """Retry ONLY until the first token arrives; never after.

            attempt: open stream ── fails before 1st token ──► retry (backoff)
                         │
                     1st token ──► from here on, no retries: an error mid-stream
                                   is raised to the caller as-is

        Why: once the user has seen "Refunds are…", a retry would start a NEW
        answer that may say something different. The user would see two
        answers glued together. So the retryable unit is "open + first token",
        and we reuse with_retries for it (same backoff, jitter, Retry-After).
        """

        async def open_and_get_first() -> tuple[AsyncIterator[str], str | None]:
            # One attempt: start the inner stream and wait for its first delta.
            deltas = self._inner.stream(
                system=system, prompt=prompt, max_tokens=max_tokens
            )
            try:
                # anext() = "give me the next item" (await-able next()).
                # The `None` default means: an empty stream returns None
                # instead of raising StopAsyncIteration.
                first = await anext(deltas, None)
            except BaseException:
                # This attempt failed (or we were cancelled): close it so its
                # HTTP connection doesn't linger, then let with_retries decide.
                await deltas.aclose()  # type: ignore[attr-defined]
                raise
            return deltas, first

        try:
            # The total budget covers time-to-first-token (all attempts +
            # backoff sleeps). It deliberately does NOT wrap the `yield`s below:
            # a long answer that is streaming fine shouldn't be cut off.
            async with asyncio.timeout(self._total_timeout_s):
                deltas, first = await with_retries(
                    open_and_get_first,
                    max_attempts=self._max_attempts,
                    sleep=self._sleep,
                )
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"no first token within {self._total_timeout_s}s"
            ) from exc

        if first is None:  # the model sent nothing at all
            return
        # aclosing: if our caller closes us early (client disconnected), the
        # inner stream is closed too, which closes the provider connection.
        async with aclosing(deltas):  # type: ignore[type-var]
            yield first
            async for delta in deltas:
                yield delta
