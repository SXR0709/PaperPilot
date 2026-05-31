"""DeepSeek adapter conversion and streaming tests."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from backend.harness.llm_adapter import DeepSeekAdapter
from backend.harness.models import Message, ToolCall, ToolSchema


class AsyncList:
    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        self._iter = iter(self._items)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class FakeCompletions:
    def __init__(self, effects):
        self.effects = list(effects)
        self.calls = 0
        self.kwargs = []

    async def create(self, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        effect = self.effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class FakeClient:
    def __init__(self, effects):
        self.completions = FakeCompletions(effects)
        self.chat = NS(completions=self.completions)


def _adapter(effects=None) -> DeepSeekAdapter:
    return DeepSeekAdapter(
        api_key="test",
        client=FakeClient(effects or []),
        retry_base_seconds=0,
    )


def test_convert_messages_with_tool_calls_and_tool_result():
    adapter = _adapter()
    converted = adapter._convert_messages(
        [
            Message(role="user", content="查 RAG"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="search_papers",
                        arguments={"query": "RAG", "depends_on": []},
                    )
                ],
            ),
            Message(role="tool", tool_call_id="c1", content='{"chunks": []}'),
        ]
    )

    assert converted[0] == {"role": "user", "content": "查 RAG"}
    assert converted[1]["content"] is None
    assert converted[1]["tool_calls"][0]["id"] == "c1"
    assert converted[1]["tool_calls"][0]["type"] == "function"
    assert converted[1]["tool_calls"][0]["function"]["name"] == "search_papers"
    assert '"query": "RAG"' in converted[1]["tool_calls"][0]["function"]["arguments"]
    assert converted[2] == {
        "role": "tool",
        "content": '{"chunks": []}',
        "tool_call_id": "c1",
    }


def test_convert_tools():
    adapter = _adapter()
    tools = adapter._convert_tools(
        [
            ToolSchema(
                name="search_papers",
                description="检索论文",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            )
        ]
    )

    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "search_papers",
                "description": "检索论文",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]


def test_response_to_chat_response_with_tool_call():
    adapter = _adapter()
    response = NS(
        choices=[
            NS(
                message=NS(
                    content=None,
                    tool_calls=[
                        NS(
                            id="c1",
                            function=NS(
                                name="search_papers",
                                arguments='{"query": "GraphRAG"}',
                            ),
                        )
                    ],
                )
            )
        ],
        usage=NS(prompt_tokens=11, completion_tokens=7),
    )

    result = adapter._response_to_chat_response(response)

    assert result.content is None
    assert result.tool_calls == [
        ToolCall(id="c1", name="search_papers", arguments={"query": "GraphRAG"})
    ]
    assert result.usage.input_tokens == 11
    assert result.usage.output_tokens == 7


@pytest.mark.asyncio
async def test_streaming_tool_call_is_yielded_after_arguments_complete():
    chunks = AsyncList(
        [
            NS(choices=[NS(delta=NS(content="我先检索", tool_calls=None), finish_reason=None)]),
            NS(
                choices=[
                    NS(
                        delta=NS(
                            content=None,
                            tool_calls=[
                                NS(
                                    index=0,
                                    id="c1",
                                    function=NS(name="search_papers", arguments='{"query"'),
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ]
            ),
            NS(
                choices=[
                    NS(
                        delta=NS(
                            content=None,
                            tool_calls=[
                                NS(
                                    index=0,
                                    id=None,
                                    function=NS(name=None, arguments=': "RAG"}'),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ]
            ),
        ]
    )
    adapter = _adapter([chunks])

    stream = await adapter.chat([Message(role="user", content="查 RAG")], stream=True)
    outputs = [chunk async for chunk in stream]

    assert outputs[0].content == "我先检索"
    assert outputs[1].tool_call == ToolCall(
        id="c1", name="search_papers", arguments={"query": "RAG"}
    )
    assert outputs[2].is_done is True
