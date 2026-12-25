"""Our neutral tool messages <-> the OpenAI chat-completions format."""

from types import SimpleNamespace as NS

from supportops_api.agent.tools import TOOLS
from supportops_api.llm.openai_client import OpenAIClient
from supportops_api.llm.types import (
    AssistantMessage,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)


async def test_tool_round_trip_format() -> None:
    client = OpenAIClient(api_key="dummy", model="m", connect_timeout=1, read_timeout=1)
    sent: dict = {}

    async def create(**kwargs):  # stands in for the SDK's network call
        sent.update(kwargs)
        function = NS(name="get_ticket", arguments='{"ticket_id": "x"}')
        call = NS(id="call_2", type="function", function=function)
        return NS(
            model="m",
            choices=[NS(message=NS(content=None, tool_calls=[call]))],
            usage=NS(prompt_tokens=10, completion_tokens=5),
        )

    client._sdk = NS(chat=NS(completions=NS(create=create)))
    result = await client.complete_with_tools(
        system="S",
        messages=[
            UserMessage("Q"),
            AssistantMessage("", (ToolCall("call_1", "search_kb", '{"query":"a"}'),)),
            ToolResultMessage("call_1", "found"),
        ],
        tools=[t.spec() for t in TOOLS],
        max_tokens=9,
    )

    assert [m["role"] for m in sent["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert sent["messages"][2]["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "search_kb", "arguments": '{"query":"a"}'},
    }
    assert sent["messages"][3]["tool_call_id"] == "call_1"
    assert [t["function"]["name"] for t in sent["tools"]] == [t.name for t in TOOLS]
    # The keys and the tenant are ours: the model must never see them as arguments.
    assert "tenant_id" not in str(sent["tools"])
    assert "idempotency" not in str(sent["tools"])

    assert result.text == ""  # None from the API becomes ""
    assert result.tool_calls == (
        ToolCall("call_2", "get_ticket", '{"ticket_id": "x"}'),
    )
