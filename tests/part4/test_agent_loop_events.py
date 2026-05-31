"""AgentLoop event-shape tests."""

from __future__ import annotations

import json

import pytest

from backend.harness.agent_loop import AgentLoop
from backend.harness.context_manager import ContextManager
from backend.harness.hooks import HookRegistry
from backend.harness.models import ChatChunk, ToolCall, ToolSuccess
from backend.harness.scheduler import Scheduler
from backend.harness.session import Session


class AsyncChunks:
    def __init__(self, chunks):
        self.chunks = chunks

    def __aiter__(self):
        self._iter = iter(self.chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def chat(self, messages, tools=None, stream=False):
        self.calls += 1
        if self.calls == 1:
            return AsyncChunks(
                [
                    ChatChunk(content="thinking"),
                    ChatChunk(
                        tool_call=ToolCall(
                            id="c1",
                            name="search_papers",
                            arguments={"query": "RAG", "depends_on": []},
                        )
                    ),
                    ChatChunk(is_done=True),
                ]
            )
        return AsyncChunks([ChatChunk(content="answer"), ChatChunk(is_done=True)])


@pytest.mark.asyncio
async def test_event_sequence_and_fields_are_complete():
    async def executor(call: ToolCall):
        return ToolSuccess(call.id, '{"chunks": []}')

    session = Session(session_id="s1", websocket=[])
    loop = AgentLoop(
        llm=FakeLLM(),
        context_manager=ContextManager(history_budget=1000),
        scheduler=Scheduler(executor=executor),
        hooks=HookRegistry(),
        tools_provider=lambda: [],
        max_steps=3,
    )

    await loop.run(session, "查 RAG")

    events = [json.loads(item) for item in session.websocket]
    assert [event["type"] for event in events] == [
        "thinking",
        "tool_call_start",
        "tool_call_end",
        "thinking",
        "final_answer",
    ]
    assert events[1]["call_id"] == "c1"
    assert events[1]["tool_name"] == "search_papers"
    assert events[1]["arguments"]["query"] == "RAG"
    assert events[2]["status"] == "success"
    assert events[-1]["content"] == "answer"
