"""Adapter: Anthropic SDK -> LLMClient contract."""

# AsyncIterator: return type of stream(); Iterator: of the context manager below.
from collections.abc import AsyncIterator, Iterator, Mapping

# @contextmanager turns a generator function into a `with` block helper:
# code before `yield` runs on entering, the try/except around `yield` catches
# whatever is raised inside the `with` body.
from contextlib import contextmanager

import anthropic

from supportops_api.llm.errors import (
    LLMClientError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from supportops_api.llm.types import LLMResult


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Retry-After in seconds, or None if missing or not a number."""
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Turn Anthropic SDK exceptions into our LLMError types.

    One place for the mapping, shared by complete() and stream(), so the two
    can't drift apart. Usage:  with _translate_errors(): <SDK calls>

    Only SDK errors are caught. GeneratorExit / CancelledError (a client
    disconnect) are not AnthropicError, so they pass through untouched.
    """
    try:
        yield  # the body of the `with` block runs here
    # Order matters: APITimeoutError is a subclass of APIConnectionError,
    # and RateLimitError/InternalServerError are subclasses of APIStatusError.
    except (anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
        raise LLMTimeoutError(str(exc)) from exc
    except anthropic.RateLimitError as exc:
        raise LLMRateLimitError(
            str(exc), retry_after=parse_retry_after(exc.response.headers)
        ) from exc
    except anthropic.InternalServerError as exc:
        raise LLMServerError(str(exc)) from exc
    except anthropic.APIStatusError as exc:
        # 529 "overloaded" is Anthropic-specific and retryable.
        if exc.status_code >= 500:
            raise LLMServerError(str(exc)) from exc
        raise LLMClientError(str(exc)) from exc
    except anthropic.AnthropicError as exc:
        raise LLMError(str(exc)) from exc


class ClaudeClient:
    def __init__(
        self, *, api_key: str, model: str, connect_timeout: float, read_timeout: float
    ) -> None:
        self._model = model
        self._sdk = anthropic.AsyncAnthropic(
            api_key=api_key,
            # Separate budgets: connect fails fast if the host is unreachable;
            # read is long because generation takes seconds. For streams, the
            # read timeout applies between chunks, not to the whole answer.
            timeout=anthropic.Timeout(read_timeout, connect=connect_timeout),
            # The SDK retries by default. We retry in one place
            # (RetryingLLMClient); leaving both on multiplies attempts
            # (3 x 3 = 9 calls) and hides the real retry count.
            max_retries=0,
        )

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        with _translate_errors():
            response = await self._sdk.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )

        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResult(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    # `async def` + `yield` = async generator: the caller does
    # `async for delta in client.stream(...)` and gets text as it arrives.
    async def stream(
        self, *, system: str, prompt: str, max_tokens: int
    ) -> AsyncIterator[str]:
        with _translate_errors():
            # messages.stream(...) opens one HTTP request whose response is SSE
            # from Anthropic. `async with` guarantees the connection is closed
            # when this block exits for ANY reason: finished, error, or the
            # caller closing us early (client disconnected). Closing it is what
            # makes the provider stop generating, so we stop paying.
            async with self._sdk.messages.stream(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            ) as response:
                # text_stream yields only the text deltas, skipping the other
                # event types (message_start, content_block_stop, ...).
                async for text in response.text_stream:
                    yield text  # pause here until the caller asks for the next one
