"""Adapter: Anthropic SDK -> LLMClient contract."""

from collections.abc import Mapping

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


class ClaudeClient:
    def __init__(
        self, *, api_key: str, model: str, connect_timeout: float, read_timeout: float
    ) -> None:
        self._model = model
        self._sdk = anthropic.AsyncAnthropic(
            api_key=api_key,
            # Separate budgets: connect fails fast if the host is unreachable;
            # read is long because generation takes seconds.
            timeout=anthropic.Timeout(read_timeout, connect=connect_timeout),
            # The SDK retries by default. We retry in one place
            # (RetryingLLMClient); leaving both on multiplies attempts
            # (3 x 3 = 9 calls) and hides the real retry count.
            max_retries=0,
        )

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        try:
            response = await self._sdk.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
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

        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResult(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
