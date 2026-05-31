"""AgentLoop integration tests with mock LLM and tools."""

from __future__ import annotations

import json

import pytest

from backend.harness.agent_loop import AgentLoop
from backend.harness.context_manager import ContextManager
from backend.harness.hooks import HookRegistry, HookTerminateError
from backend.harness.models import ChatChunk, ChatResponse, Message, ToolCall, ToolSuccess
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
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def chat(self, messages, tools=None, stream=False):
        self.calls.append({"messages": messages, "tools": tools, "stream": stream})
        response = self.responses.pop(0)
        if isinstance(response, list):
            return AsyncChunks(response)
        return response


def parse_events(session: Session):
    return [json.loads(item) for item in session.websocket]


def make_loop(llm, executor=None, hooks=None, max_steps=5):
    scheduler = Scheduler(executor=executor or (lambda call: ToolSuccess(call.id, "{}")))
    return AgentLoop(
        llm=llm,
        context_manager=ContextManager(history_budget=1000),
        scheduler=scheduler,
        hooks=hooks or HookRegistry(),
        tools_provider=lambda: [],
        max_steps=max_steps,
    )


@pytest.mark.asyncio
async def test_direct_final_answer_finishes_in_one_step():
    llm = FakeLLM([[ChatChunk(content="最终答案"), ChatChunk(is_done=True)]])
    session = Session(session_id="s1", websocket=[])

    await make_loop(llm).run(session, "问题")

    events = parse_events(session)
    assert [e["type"] for e in events] == ["thinking", "final_answer"]
    assert events[-1]["content"] == "最终答案"
    assert session.messages[-1] == Message(role="assistant", content="最终答案")


@pytest.mark.asyncio
async def test_tool_call_then_final_answer():
    llm = FakeLLM(
        [
            [
                ChatChunk(content="先检索"),
                ChatChunk(
                    tool_call=ToolCall(
                        id="c1",
                        name="search_papers",
                        arguments={"query": "RAG", "depends_on": []},
                    )
                ),
                ChatChunk(is_done=True),
            ],
            [ChatChunk(content="基于工具结果回答"), ChatChunk(is_done=True)],
        ]
    )

    async def executor(call: ToolCall):
        return ToolSuccess(call.id, '{"result": "ok"}')

    session = Session(session_id="s1", websocket=[])
    await make_loop(llm, executor=executor).run(session, "查 RAG")

    events = parse_events(session)
    assert [e["type"] for e in events] == [
        "thinking",
        "tool_call_start",
        "tool_call_end",
        "thinking",
        "final_answer",
    ]
    assert any(m.role == "tool" and m.tool_call_id == "c1" for m in session.messages)


@pytest.mark.asyncio
async def test_reaches_max_steps():
    repeating = [
        ChatChunk(
            tool_call=ToolCall(id="c1", name="loop", arguments={"depends_on": []})
        ),
        ChatChunk(is_done=True),
    ]
    llm = FakeLLM([repeating, repeating])
    session = Session(session_id="s1", websocket=[])

    await make_loop(llm, max_steps=2).run(session, "循环")

    assert parse_events(session)[-1] == {"type": "terminated", "reason": "达到最大步数"}


@pytest.mark.asyncio
async def test_stop_requested_terminates_before_llm_call():
    llm = FakeLLM([])
    session = Session(session_id="s1", websocket=[], stop_requested=True)

    await make_loop(llm).run(session, "问题")

    assert parse_events(session)[-1] == {"type": "terminated", "reason": "用户手动停止"}
    assert llm.calls == []


@pytest.mark.asyncio
async def test_hook_terminate_exits_cleanly():
    hooks = HookRegistry()

    def terminate(**_):
        raise HookTerminateError("用户取消")

    hooks.register("pre_llm_call", terminate)
    llm = FakeLLM([])
    session = Session(session_id="s1", websocket=[])

    await make_loop(llm, hooks=hooks).run(session, "问题")

    assert parse_events(session)[-1] == {"type": "terminated", "reason": "用户取消"}
