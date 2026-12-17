"""Test doubles: no network, no API keys, fully controlled behaviour."""

import json

from supportops_api.llm.errors import LLMError
from supportops_api.llm.types import LLMResult


# **overrides collects any keyword arguments into a dict, e.g.
# model_json(confidence=7.5) -> overrides == {"confidence": 7.5}.
def model_json(**overrides) -> str:
    """A valid model reply (cites a real demo chunk); override fields to break it."""
    reply = {
        "answer": "Refunds are accepted within 30 days.",
        "citations": ["demo_refund#1"],
        "confidence": 0.9,
        "needs_escalation": False,
    }
    reply.update(overrides)  # replace/add the given keys
    return json.dumps(reply)  # dict -> JSON text, like the model would send


class FakeLLMClient:
    """Satisfies the LLMClient protocol. Returns scripted replies in order (the
    last one repeats once the script runs out), or raises the given error, and
    records every call so tests can assert on what was sent.

        FakeLLMClient(replies=["not json", model_json()])
        -> 1st complete() returns "not json", 2nd returns valid JSON
    """

    def __init__(
        self,
        reply: str | None = None,
        error: LLMError | None = None,
        replies: list[str] | None = None,
    ):
        # `replies or [...]`: use the scripted list if given, else a one-item list.
        # `a if cond else b` is Python's ternary (cond ? a : b in TypeScript).
        self.replies = replies or [reply if reply is not None else model_json()]
        self.error = error
        self.calls: list[dict] = []  # every call recorded, for assertions

    async def complete(self, *, system: str, prompt: str, max_tokens: int) -> LLMResult:
        self.calls.append(
            {"system": system, "prompt": prompt, "max_tokens": max_tokens}
        )
        if self.error is not None:
            raise self.error
        # Call 1 -> replies[0], call 2 -> replies[1], ...; min() keeps the index
        # inside the list, so the last reply repeats once the script runs out.
        index = min(len(self.calls) - 1, len(self.replies) - 1)
        return LLMResult(
            text=self.replies[index], model="fake", input_tokens=1, output_tokens=1
        )
