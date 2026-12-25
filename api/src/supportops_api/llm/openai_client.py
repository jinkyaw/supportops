"""Adapter: OpenAI SDK -> LLMClient contract. Same shape as ClaudeClient."""

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any

import openai

from supportops_api.llm.anthropic_client import parse_retry_after
from supportops_api.llm.errors import (
    LLMClientError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from supportops_api.llm.types import (
    AssistantMessage,
    LLMResult,
    Message,
    StreamUsage,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)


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


def cached_tokens(usage: object) -> int | None:
    """Cached part of the prompt, or None if the server didn't report it.

    OpenAI and Groq cache automatically and report it here:
        usage.prompt_tokens_details.cached_tokens   (a PART of prompt_tokens)
    Ollama and older servers omit prompt_tokens_details entirely -> None
    ("not reported"), which is different from 0 ("reported: no cache hit").
    getattr(obj, name, None): read an attribute that may not exist, no error.
    """
    details = getattr(usage, "prompt_tokens_details", None)
    return getattr(details, "cached_tokens", None) if details is not None else None


def to_openai_message(message: Message) -> dict[str, Any]:
    """Our neutral message -> the chat-completions format (OpenAI, Groq, Ollama)."""
    # match/case on a class: like a switch over a TypeScript discriminated union.
    match message:
        case UserMessage():
            return {"role": "user", "content": message.text}
        case ToolResultMessage():
            # tool_call_id links this result to the call that asked for it.
            return {
                "role": "tool",
                "tool_call_id": message.call_id,
                "content": message.content,
            }
        case AssistantMessage():
            out: dict[str, Any] = {"role": "assistant", "content": message.text}
            if message.tool_calls:
                out["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in message.tool_calls
                ]
            return out


def to_openai_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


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
            cached_input_tokens=cached_tokens(usage),
        )

    async def complete_with_tools(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int,
    ) -> LLMResult:
        with _translate_errors():
            response = await self._sdk.chat.completions.create(
                model=self._model,
                max_completion_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    *(to_openai_message(m) for m in messages),
                ],
                tools=[to_openai_tool(t) for t in tools],
            )
        message = response.choices[0].message
        usage = response.usage
        return LLMResult(
            text=message.content or "",  # None when the model only calls tools
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            cached_input_tokens=cached_tokens(usage),
            tool_calls=tuple(
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in message.tool_calls or []
                if c.type == "function"
            ),
        )

    async def stream(
        self, *, system: str, prompt: str, max_tokens: int
    ) -> AsyncIterator[str | StreamUsage]:
        with _translate_errors():
            # stream=True: the SDK returns an AsyncStream of chunks instead of
            # one finished response.
            response = await self._sdk.chat.completions.create(
                model=self._model,
                max_completion_tokens=max_tokens,
                messages=self._messages(system, prompt),
                stream=True,
                # Ask for one extra final chunk with token counts (empty
                # `choices`, filled `usage`). Without it, streams report none.
                stream_options={"include_usage": True},
            )
            # `async with` closes the HTTP connection on exit (done, error, or
            # the caller closing us early), so generation and billing stop.
            async with response:
                async for chunk in response:
                    # Some chunks carry no text (role header, finish reason),
                    # so skip anything without content.
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                    if chunk.usage is not None:  # only on the final chunk
                        yield StreamUsage(
                            model=chunk.model,
                            input_tokens=chunk.usage.prompt_tokens,
                            output_tokens=chunk.usage.completion_tokens,
                            cached_input_tokens=cached_tokens(chunk.usage),
                        )
