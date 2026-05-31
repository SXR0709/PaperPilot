from __future__ import annotations

import json

import pytest

from backend.harness.models import ToolCall
from backend.harness.session import Session
from backend.hooks_impl.loop_detector import REFLECTION_MESSAGE, detect_repeated_tool_calls, reset_loop_state


@pytest.fixture(autouse=True)
def clean_loop_state():
    reset_loop_state()
    yield
    reset_loop_state()


def call(query: str = "RAG") -> ToolCall:
    return ToolCall(id="c1", name="search_papers", arguments={"query": query})


@pytest.mark.asyncio
async def test_two_repeated_calls_do_not_trigger():
    session = Session(session_id="s1", websocket=[])

    await detect_repeated_tool_calls(session, [call()])
    await detect_repeated_tool_calls(session, [call()])

    assert session.messages == []
    assert session.websocket == []


@pytest.mark.asyncio
async def test_three_repeated_calls_inject_reflection_and_event():
    session = Session(session_id="s1", websocket=[])

    for _ in range(3):
        await detect_repeated_tool_calls(session, [call()])

    assert session.messages[-1].content == REFLECTION_MESSAGE
    event = json.loads(session.websocket[-1])
    assert event["type"] == "loop_warning"


@pytest.mark.asyncio
async def test_different_signature_resets_window():
    session = Session(session_id="s1", websocket=[])

    await detect_repeated_tool_calls(session, [call("RAG")])
    await detect_repeated_tool_calls(session, [call("RAG")])
    await detect_repeated_tool_calls(session, [call("GraphRAG")])

    assert session.messages == []


@pytest.mark.asyncio
async def test_fourth_repeated_call_triggers_again():
    session = Session(session_id="s1", websocket=[])

    for _ in range(4):
        await detect_repeated_tool_calls(session, [call()])

    assert len(session.messages) == 2
