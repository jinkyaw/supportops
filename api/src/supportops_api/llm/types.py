"""The contract every provider adapter implements."""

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
