"""Streaming answers: stream prose now, validate citations at the end.

    request ──► retrieve() ──► chunks (OUR source of truth: sent IDs)
                                   │
                                   ▼
              llm.stream(prompt: plain text + inline [source_id] markers)
                                   │
          ┌──── every delta ───────┤
          ▼                        ▼ stream finished
   event: token {text}      find every [marker] in the full text
   (1st one = TTFT)               │
                                  ▼
                     event: done {citations (valid only, snippet from OUR
                                  chunks), needs_escalation, citation_warning}

   LLM error (retries already spent, or mid-stream) ──► event: error, no done

Why validate at the END: tokens are on the user's screen before we can check
them. Streaming turns validation from a gate into an audit. The guarantee is
kept by flagging: an unknown citation -> needs_escalation=True and
citation_warning=True, so the UI marks the answer as unverified.

Why plain text, not JSON: partial JSON ('{"answer": "Ref') is useless to show.
Inline markers stream as readable text and are easy to check afterwards.

Every stream ends with exactly one `done` or one `error` event (or nothing, if
the client disconnected), and one log line with the TTFT.
"""

import asyncio
import logging
import re  # regular expressions: find the [source_id] markers in the text
import time
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from supportops_api.answer import MAX_ANSWER_TOKENS, build_prompt
from supportops_api.llm.errors import LLMError
from supportops_api.llm.types import LLMClient
from supportops_api.retrieval import Chunk

logger = logging.getLogger(__name__)

# Same grounding rules as answer.py, but plain text with inline markers.
STREAM_SYSTEM_PROMPT = (
    "You are a customer-support assistant. Answer only from the provided sources. "
    "Write plain text, no JSON and no markdown. After each sentence that uses a "
    "source, cite it inline with its id in square brackets, e.g. [demo_refund#1]. "
    "If the sources don't answer the question, say so briefly and cite nothing."
)

# A citation marker: "[" + doc + "#" + section + "]", e.g. [demo_refund#1].
# ( ... ) is the capture group: findall returns just the id inside the brackets.
CITATION_MARKER = re.compile(r"\[([A-Za-z0-9_\-]+#[A-Za-z0-9_\-]+)\]")

FALLBACK_MESSAGE = "Sorry, I can't answer right now. A support agent will follow up."


@dataclass(frozen=True)
class StreamEvent:
    """One SSE event, HTTP-free so it's testable without a server.
    The route turns it into fastapi.sse.ServerSentEvent."""

    event: str  # "token" | "done" | "error"
    # field(default_factory=dict): a fresh {} per instance (a shared mutable
    # default would be one dict for every event, a classic Python bug).
    data: dict[str, Any] = field(default_factory=dict)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


async def stream_answer(
    llm: LLMClient,
    question: str,
    chunks: list[Chunk],
    *,
    started_at: float,
    clock: Callable[[], float] = time.perf_counter,
) -> AsyncIterator[StreamEvent]:
    """Yield token events as the model writes, then one done or error event.

    started_at: clock() value when the HTTP request arrived (taken by the
    route BEFORE retrieval), so ttft_ms is what the user feels: retrieval +
    queueing + provider time to first token.
    clock: injectable so tests can assert exact timings.
    """
    by_id = {c.id: c for c in chunks}  # chunk ID -> chunk (OUR sent IDs)
    parts: list[str] = []  # every delta, joined at the end for validation
    ttft_ms: int | None = None  # set on the first token
    outcome = "client_disconnected"  # overwritten unless we're cancelled/closed

    try:
        # aclosing: if OUR caller stops early, the LLM stream is closed too,
        # which closes the provider connection (no tokens paid for nothing).
        async with aclosing(
            llm.stream(
                system=STREAM_SYSTEM_PROMPT,
                prompt=build_prompt(question, chunks),
                max_tokens=MAX_ANSWER_TOKENS,
            )
        ) as deltas:  # type: ignore[type-var]
            async for delta in deltas:
                if ttft_ms is None:
                    ttft_ms = _ms(clock() - started_at)
                parts.append(delta)
                yield StreamEvent("token", {"text": delta})

    except LLMError as exc:
        # Before the first token: retries already happened in the client.
        # After it: we can't retry (see RetryingLLMClient.stream). Either way
        # the user gets an honest error event, never a half-silent stream.
        outcome = "llm_error_mid_stream" if parts else "llm_error_before_first_token"
        logger.warning("stream_llm_error error_type=%s", type(exc).__name__)
        try:
            yield StreamEvent(
                "error", {"message": FALLBACK_MESSAGE, "needs_escalation": True}
            )
        finally:
            _log_finished(outcome, ttft_ms, started_at, clock, parts)
        return

    except (asyncio.CancelledError, GeneratorExit):
        # Client disconnected (server cancels us, or the caller closed us).
        # Log it and re-raise: swallowing cancellation breaks asyncio.
        _log_finished(outcome, ttft_ms, started_at, clock, parts)
        raise

    # --- The stream finished: audit the citations against what WE sent. -----
    text = "".join(parts)
    # dict.fromkeys keeps the first occurrence of each id, in order (dedupe).
    cited = list(dict.fromkeys(CITATION_MARKER.findall(text)))
    valid = [cid for cid in cited if cid in by_id]
    unknown_count = len(cited) - len(valid)
    if unknown_count:
        # Count only: the ids are model output and could echo user text.
        logger.warning("stream_unknown_citations count=%d", unknown_count)

    outcome = "ok"
    try:
        yield StreamEvent(
            "done",
            {
                # Snippets come from OUR chunks, never from the model's text.
                "citations": [
                    {"source_id": cid, "snippet": by_id[cid].text} for cid in valid
                ],
                # Escalate if anything was unverifiable, or nothing was cited
                # (an uncited policy answer can't be trusted either).
                "needs_escalation": unknown_count > 0 or not valid,
                # Tells the UI to mark the already-shown answer as unverified.
                "citation_warning": unknown_count > 0,
            },
        )
    finally:
        _log_finished(outcome, ttft_ms, started_at, clock, parts)


def _log_finished(
    outcome: str,
    ttft_ms: int | None,
    started_at: float,
    clock: Callable[[], float],
    parts: list[str],
) -> None:
    """One line per stream: the numbers we graph (TTFT p50/p95, duration,
    outcome mix). Sizes, not content: never the question or answer text."""
    logger.info(
        "stream_finished outcome=%s ttft_ms=%s total_ms=%d deltas=%d chars=%d",
        outcome,
        ttft_ms,  # None (logged as "None") if no token ever arrived
        _ms(clock() - started_at),
        len(parts),
        sum(len(p) for p in parts),
    )
