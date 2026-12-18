"""Streaming: orchestrator (stream_answer), retry-before-first-token, SSE route.

Cases (each maps to a design decision, see stream_answer.py):
  orchestrator  happy path / unknown citation / no citation / error before 1st
                token / error mid-stream / early close closes the LLM stream /
                TTFT logged, no question text in logs
  retry         retries before 1st token / never after / non-retryable not retried
  route         SSE wire format end to end / tenant_id 422 / error event
"""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from supportops_api.llm.errors import LLMClientError, LLMServerError
from supportops_api.llm.retry import RetryingLLMClient
from supportops_api.main import create_app
from supportops_api.retrieval import DEMO_CHUNKS
from supportops_api.stream_answer import StreamEvent, stream_answer
from tests.fakes import FakeLLMClient

CHUNKS = list(DEMO_CHUNKS)


async def collect(llm: FakeLLMClient | RetryingLLMClient, **kw) -> list[StreamEvent]:
    """Run the orchestrator to the end and return every event."""
    return [ev async for ev in stream_answer(llm, "q", CHUNKS, started_at=0.0, **kw)]


# --- Orchestrator -----------------------------------------------------------


async def test_streams_tokens_then_done_with_our_snippets() -> None:
    events = await collect(FakeLLMClient())

    assert [e.event for e in events] == ["token", "token", "token", "done"]
    assert "".join(e.data["text"] for e in events[:-1]).startswith("Refunds are")
    done = events[-1].data
    assert done["citations"] == [
        {
            "source_id": "demo_refund#1",
            # snippet is OUR chunk text, not anything the model wrote
            "snippet": "Refunds are accepted within 30 days of purchase.",
        }
    ]
    assert done["needs_escalation"] is False
    assert done["citation_warning"] is False


async def test_unknown_citation_is_flagged_and_dropped() -> None:
    llm = FakeLLMClient(streams=[["See [demo_refund#1] and [policy#99]."]])

    done = (await collect(llm))[-1]

    assert done.event == "done"
    assert [c["source_id"] for c in done.data["citations"]] == ["demo_refund#1"]
    assert done.data["needs_escalation"] is True  # already shown: escalate
    assert done.data["citation_warning"] is True  # UI marks it unverified


async def test_marker_split_across_deltas_still_counts() -> None:
    # Providers split text anywhere; validation runs on the joined text.
    llm = FakeLLMClient(streams=[["Yes [demo_ref", "und#1]."]])

    done = (await collect(llm))[-1]

    assert [c["source_id"] for c in done.data["citations"]] == ["demo_refund#1"]


async def test_no_citation_means_escalation() -> None:
    llm = FakeLLMClient(streams=[["I'm not sure."]])

    done = (await collect(llm))[-1]

    assert done.data["citations"] == []
    assert done.data["needs_escalation"] is True
    assert done.data["citation_warning"] is False


async def test_error_before_first_token_sends_only_error() -> None:
    llm = FakeLLMClient(streams=[[LLMClientError("401")]])

    events = await collect(llm)

    assert [e.event for e in events] == ["error"]
    assert events[0].data["needs_escalation"] is True


async def test_error_mid_stream_sends_tokens_then_error_no_done() -> None:
    llm = FakeLLMClient(streams=[["Refunds are", LLMServerError("boom")]])

    events = await collect(llm)

    assert [e.event for e in events] == ["token", "error"]


async def test_early_close_closes_the_llm_stream() -> None:
    # Simulates a client disconnect: the consumer stops after one event.
    llm = FakeLLMClient()
    gen = stream_answer(llm, "q", CHUNKS, started_at=0.0)

    first = await anext(gen)
    await gen.aclose()  # what FastAPI does when the client goes away

    assert first.event == "token"
    assert llm.streams_closed == 1  # upstream closed -> no more tokens paid for


async def test_ttft_logged_without_question_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    times = iter([0.25, 0.9])  # 1st token at 250 ms, finish at 900 ms
    caplog.set_level(logging.INFO, logger="supportops_api.stream_answer")

    events = [
        ev
        async for ev in stream_answer(
            FakeLLMClient(),
            "my email is a@b.com",
            CHUNKS,
            started_at=0.0,
            clock=lambda: next(times),
        )
    ]

    assert events[-1].event == "done"
    line = next(
        r.getMessage() for r in caplog.records if "stream_finished" in r.getMessage()
    )
    assert "outcome=ok" in line
    assert "ttft_ms=250" in line
    assert "total_ms=900" in line
    assert "a@b.com" not in caplog.text  # never log user text


# --- Retry wrapper: retry only before the first token -------------------------


class RecordSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


async def test_retries_when_failing_before_first_token() -> None:
    fake = FakeLLMClient(streams=[[LLMServerError("529")], ["Hello"]])
    sleep = RecordSleep()
    client = RetryingLLMClient(fake, sleep=sleep)

    deltas = [d async for d in client.stream(system="s", prompt="p", max_tokens=5)]

    assert deltas == ["Hello"]
    assert fake.stream_calls == 2
    assert len(sleep.delays) == 1
    assert fake.streams_closed == 2  # the failed attempt was closed too


async def test_never_retries_after_first_token() -> None:
    fake = FakeLLMClient(streams=[["Refunds are", LLMServerError("drop")], ["Other"]])
    client = RetryingLLMClient(fake, sleep=RecordSleep())

    received: list[str] = []
    with pytest.raises(LLMServerError):
        async for d in client.stream(system="s", prompt="p", max_tokens=5):
            received.append(d)

    assert received == ["Refunds are"]  # no second answer glued on
    assert fake.stream_calls == 1


async def test_non_retryable_error_is_not_retried() -> None:
    fake = FakeLLMClient(streams=[[LLMClientError("401")]])
    client = RetryingLLMClient(fake, sleep=RecordSleep())

    with pytest.raises(LLMClientError):
        async for _ in client.stream(system="s", prompt="p", max_tokens=5):
            pass

    assert fake.stream_calls == 1


# --- Route: SSE end to end ------------------------------------------------------


def parse_sse(body: str) -> list[tuple[str, dict]]:
    """Wire format -> [(event, data)]. Events are separated by a blank line."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_route_streams_sse(client: TestClient) -> None:
    response = client.post("/v1/ask/stream", json={"question": "refund?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["token", "token", "token", "done"]
    assert events[-1][1]["citations"][0]["source_id"] == "demo_refund#1"


def test_route_rejects_client_sent_tenant_id(client: TestClient) -> None:
    response = client.post(
        "/v1/ask/stream", json={"question": "hi", "tenant_id": "other"}
    )

    assert response.status_code == 422


def test_route_sends_error_event_when_llm_fails() -> None:
    fake = FakeLLMClient(streams=[[LLMClientError("401")]])
    client = TestClient(create_app(llm_client=fake))

    response = client.post("/v1/ask/stream", json={"question": "refund?"})

    assert response.status_code == 200  # headers were already sent
    assert [name for name, _ in parse_sse(response.text)] == ["error"]
