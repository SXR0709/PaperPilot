from __future__ import annotations

import asyncio
import json

import pytest

from backend.harness.hooks import HookTerminateError
from backend.harness.models import ToolCall
from backend.harness.session import Session
from backend.hooks_impl.hil import HIL_REQUIRED_TOOLS, build_hil_description, hil_confirmation


@pytest.mark.asyncio
async def test_non_hil_tool_passes():
    session = Session(session_id="s1", websocket=[])

    await hil_confirmation(ToolCall(id="c1", name="search_papers", arguments={}), session=session)

    assert session.websocket == []


@pytest.mark.asyncio
async def test_move_file_waits_for_confirm():
    session = Session(session_id="s1", websocket=[])
    call = ToolCall(id="c1", name="move_file", arguments={"src": "a.pdf", "dst": "b.pdf"})

    task = asyncio.create_task(hil_confirmation(call, session=session))
    await asyncio.sleep(0)
    event = json.loads(session.websocket[0])
    assert event["type"] == "hil_request"
    assert "a.pdf" in event["description"]

    await session.hil_queue.put("confirm")
    await task


@pytest.mark.asyncio
async def test_concurrent_hil_requests_are_serialized():
    session = Session(session_id="s1", websocket=[])
    first = ToolCall(id="c1", name="create_folder", arguments={"path": "data/papers/长尾分布学习"})
    second = ToolCall(id="c2", name="create_folder", arguments={"path": "data/papers/RAG"})

    first_task = asyncio.create_task(hil_confirmation(first, session=session))
    second_task = asyncio.create_task(hil_confirmation(second, session=session))
    await asyncio.sleep(0)

    assert len(session.websocket) == 1
    first_event = json.loads(session.websocket[0])
    assert first_event["type"] == "hil_request"
    assert first_event["call_id"] in {"c1", "c2"}

    await session.hil_queue.put("confirm")
    await (first_task if first_event["call_id"] == "c1" else second_task)
    await asyncio.sleep(0)

    assert len(session.websocket) == 2
    second_event = json.loads(session.websocket[1])
    assert second_event["type"] == "hil_request"
    assert second_event["call_id"] == ({"c1", "c2"} - {first_event["call_id"]}).pop()

    await session.hil_queue.put("confirm")
    await asyncio.gather(first_task, second_task)


@pytest.mark.asyncio
async def test_delete_file_cancel_raises():
    session = Session(session_id="s1", websocket=[])
    call = ToolCall(id="c1", name="delete_file", arguments={"path": "paper.pdf"})

    task = asyncio.create_task(hil_confirmation(call, session=session))
    await asyncio.sleep(0)
    await session.hil_queue.put({"action": "cancel"})

    with pytest.raises(HookTerminateError):
        await task


def test_ask_user_not_in_hil_tools():
    assert "ask_user" not in HIL_REQUIRED_TOOLS


def test_write_file_description_modes(tmp_path):
    path = tmp_path / "note.md"
    assert "创建新文件" in build_hil_description("write_file", {"path": str(path), "mode": "write"})
    path.write_text("old", encoding="utf-8")
    assert "覆盖已有文件" in build_hil_description("write_file", {"path": str(path), "mode": "write"})
    assert "追加内容" in build_hil_description("write_file", {"path": str(path), "mode": "append"})
