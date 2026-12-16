"""Test doubles: no network, no API keys, fully controlled behaviour."""

from supportops_api.llm.errors import LLMError
from supportops_api.llm.types import LLMResult


class FakeLLMClient:
    """Satisfies the LLMClient protocol. Returns a fixed reply, or raises the
    given error, and records every call so tests can assert on what was sent.
    """

    def __init__(self, reply: str = "fake answer", error: LLMError | None = None):
        self.reply = reply
        self.error = error
        self.calls: list[dict] = []

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        self.calls.append(
            {"system": system, "prompt": prompt, "max_tokens": max_tokens}
        )
        if self.error is not None:
            raise self.error
        return LLMResult(text=self.reply, model="fake", input_tokens=1, output_tokens=1)
