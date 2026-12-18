"""The contract every provider adapter implements."""

# AsyncIterator[str] = something you can `async for` over that yields strings
# (like an AsyncIterable<string> in TypeScript).
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    """Provider-neutral result. Token counts feed cost tracking later."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int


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
