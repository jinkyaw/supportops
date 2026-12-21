"""answer_question must record every LLM call we paid for."""

from supportops_api.answer import answer_question
from supportops_api.llm.types import LLMResult
from supportops_api.retrieval import retrieve
from tests.fakes import FakeLLMClient, model_json


async def run(replies: list[str]) -> list[LLMResult]:
    calls: list[LLMResult] = []  # answer_question adds to this list
    question = "What is the refund policy?"
    await answer_question(
        FakeLLMClient(replies=replies), question, retrieve(question), calls
    )
    return calls


async def test_valid_first_reply_records_one_call() -> None:
    assert len(await run([model_json()])) == 1


async def test_repair_records_both_calls() -> None:
    assert len(await run(["not json", model_json()])) == 2


async def test_two_invalid_replies_still_record_both_calls() -> None:
    assert len(await run(["not json", "still not json"])) == 2
