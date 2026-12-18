"""Adapter: OpenAI SDK -> LLMClient contract. Same shape as ClaudeClient."""

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

import openai

from supportops_api.llm.anthropic_client import parse_retry_after
from supportops_api.llm.errors import (
    LLMClientError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from supportops_api.llm.types import LLMResult


@contextmanager
def _translate_errors() -> Iterator[None]:
    """OpenAI SDK exceptions -> our LLMError types (same idea as the Anthropic
    adapter). Shared by complete() and stream()."""
    try:
        yield
    except (openai.APITimeoutError, openai.APIConnectionError) as exc:
        raise LLMTimeoutError(str(exc)) from exc
    except openai.RateLimitError as exc:
        raise LLMRateLimitError(
            str(exc), retry_after=parse_retry_after(exc.response.headers)
        ) from exc
    except openai.InternalServerError as exc:
        raise LLMServerError(str(exc)) from exc
    except openai.APIStatusError as exc:
        if exc.status_code >= 500:
            raise LLMServerError(str(exc)) from exc
        raise LLMClientError(str(exc)) from exc
    except openai.OpenAIError as exc:
        raise LLMError(str(exc)) from exc


class OpenAIClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        connect_timeout: float,
        read_timeout: float,
        # None = api.openai.com. Set it to talk to Groq, Ollama or any other
        # server that speaks the OpenAI chat-completions format.
        base_url: str | None = None,
    ) -> None:
        self._model = model
        self._sdk = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=openai.Timeout(read_timeout, connect=connect_timeout),
            max_retries=0,  # retries live in RetryingLLMClient only
        )

    def _messages(self, system: str, prompt: str) -> list[dict[str, str]]:
        # OpenAI has no separate system parameter: it's the first message.
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        with _translate_errors():
            response = await self._sdk.chat.completions.create(
                model=self._model,
                max_completion_tokens=max_tokens,
                messages=self._messages(system, prompt),
            )

        usage = response.usage
        return LLMResult(
            text=response.choices[0].message.content or "",
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

    async def stream(
        self, *, system: str, prompt: str, max_tokens: int
    ) -> AsyncIterator[str]:
        with _translate_errors():
            # stream=True: the SDK returns an AsyncStream of chunks instead of
            # one finished response.
            response = await self._sdk.chat.completions.create(
                model=self._model,
                max_completion_tokens=max_tokens,
                messages=self._messages(system, prompt),
                stream=True,
            )
            # `async with` closes the HTTP connection on exit (done, error, or
            # the caller closing us early), so generation and billing stop.
            async with response:
                async for chunk in response:
                    # Some chunks carry no text (role header, finish reason),
                    # so skip anything without content.
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
