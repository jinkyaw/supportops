"""Adapter: OpenAI SDK -> LLMClient contract. Same shape as ClaudeClient."""

import httpx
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


class OpenAIClient:
    def __init__(
        self, *, api_key: str, model: str, connect_timeout: float, read_timeout: float
    ) -> None:
        self._model = model
        self._sdk = openai.AsyncOpenAI(
            api_key=api_key,
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            max_retries=0,  # retries live in RetryingLLMClient only
        )

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        try:
            response = await self._sdk.chat.completions.create(
                model=self._model,
                max_completion_tokens=max_tokens,
                # OpenAI has no separate system parameter: it's the first message.
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            )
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

        usage = response.usage
        return LLMResult(
            text=response.choices[0].message.content or "",
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )
