"""Test doubles: no network, no API keys, fully controlled behaviour."""

import json
from collections.abc import AsyncIterator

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
        streams: list[list[str | LLMError]] | None = None,
    ):
        # `replies or [...]`: use the scripted list if given, else a one-item list.
        # `a if cond else b` is Python's ternary (cond ? a : b in TypeScript).
        self.replies = replies or [reply if reply is not None else model_json()]
        self.error = error
        self.calls: list[dict] = []  # every call recorded, for assertions
        # stream(): one script per call; each item is a text delta to yield or
        # an LLMError to raise at that point. Examples:
        #   [["Refunds", " are"]]               -> yields two deltas
        #   [[LLMServerError("x")], ["Hi"]]     -> call 1 fails before any token,
        #                                          call 2 yields "Hi"
        #   [["Refunds", LLMServerError("x")]] -> fails mid-stream
        self.streams = streams or [DEFAULT_STREAM]
        self.stream_calls = 0
        self.streams_closed = 0  # how many streams ran their cleanup (finally)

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

    async def stream(
        self, *, system: str, prompt: str, max_tokens: int
    ) -> AsyncIterator[str]:
        self.calls.append(
            {"system": system, "prompt": prompt, "max_tokens": max_tokens}
        )
        script = self.streams[min(self.stream_calls, len(self.streams) - 1)]
        self.stream_calls += 1
        try:
            for item in script:
                if isinstance(item, LLMError):
                    raise item
                yield item
        finally:
            # Runs on normal end, on error, AND when the consumer closes us
            # early: the stand-in for "provider HTTP connection closed".
            self.streams_closed += 1


# A valid streamed answer: cites a real demo chunk with an inline marker.
DEFAULT_STREAM: list[str | LLMError] = [
    "Refunds are accepted ",
    "within 30 days ",
    "[demo_refund#1].",
]
