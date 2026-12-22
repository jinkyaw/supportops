"""The contract every provider adapter implements."""

# AsyncIterator[str] = something you can `async for` over that yields strings
# (like an AsyncIterable<string> in TypeScript).
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    """Provider-neutral result. Token counts feed the cost ledger.

    input_tokens is the TOTAL input. The two cache fields are PARTS of it:

        input_tokens = uncached + cached_input_tokens + cache_write_input_tokens
                       full rate   cache-read rate       cache-write rate

    None = the provider didn't report it (e.g. Ollama has no prompt caching).
    Providers report differently, and each adapter converts to this shape:
      OpenAI/Groq: prompt_tokens is the total; cached = prompt_tokens_details.cached_tokens
      Anthropic:   input_tokens is only the UNCACHED part; total = input_tokens
                   + cache_read_input_tokens + cache_creation_input_tokens
    """

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None  # Anthropic only (explicit caching)


@dataclass(frozen=True)
class StreamUsage:
    """Token counts for one stream. ADAPTERS yield it as the LAST item of
    stream(), after the text. Only RecordingLLMClient (ledger.py), which always
    sits directly above an adapter, sees it: it records the usage and passes
    only text upward, so everything above it still gets plain `str` deltas.

    No usage arrives if the stream fails or is closed early: that attempt's
    tokens stay unknown (NULL), the honest answer.
    """

    model: str
    input_tokens: int  # total, same convention as LLMResult
    output_tokens: int
    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None


class LLMClient(Protocol):
    """Structural interface (like a TypeScript interface): any class with this
    method matches, no inheritance needed. Adapters, the retry wrapper and the
    test fake all satisfy it, so they're interchangeable.
    """

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        """Return the model's reply. Raises only LLMError subclasses."""
        ...

    # Not `async def` here: implementations are async GENERATOR functions
    # (`async def` + `yield`). Calling one doesn't run it; it returns an
    # AsyncIterator immediately, and the body runs as the caller iterates.
    def stream(
        self, *, system: str, prompt: str, max_tokens: int
    ) -> AsyncIterator[str]:
        """Yield the reply as text deltas ("Refunds", " are", ...) as they arrive.

        Raises only LLMError subclasses. Closing the iterator early (client
        disconnected) must close the upstream HTTP stream, so the provider
        stops generating and we stop paying for tokens nobody reads.
        """
        ...
