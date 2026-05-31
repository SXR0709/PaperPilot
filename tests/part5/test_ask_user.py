from __future__ import annotations

import asyncio
import json

import pytest

from backend.harness.session import Session
from backend.harness.tool_runtime import ToolError
from backend.tools import configure_tools
from backend.tools.ask_user import ask_user


@pytest.mark.asyncio
async def test_ask_user_sends_event_and_waits_for_answer(tool_env):
    session = Session(session_id="s1", websocket=[])
    configure_tools(session=session)

    task = asyncio.create_task(ask_user("按主题还是时间？"))
    await asyncio.sleep(0)
    event = json.loads(session.websocket[0])
    assert event["type"] == "ask_user_request"
    assert event["question"] == "按主题还是时间？"

    await session.hil_queue.put("按主题")
    result = await task

    assert result == {"question": "按主题还是时间？", "answer": "按主题"}


@pytest.mark.asyncio
async def test_ask_user_empty_question(tool_env):
    with pytest.raises(ToolError) as exc:
        await ask_user(" ")

    assert exc.value.error_code == "EMPTY_QUESTION"
