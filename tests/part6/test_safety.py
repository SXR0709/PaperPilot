from __future__ import annotations

import asyncio
import json

import pytest

from backend.harness.hooks import HookTerminateError
from backend.harness.models import ToolCall
from backend.harness.session import Session
from backend.hooks_impl.hil import hil_confirmation
from backend.hooks_impl.loop_detector import detect_repeated_tool_calls, reset_loop_state
from backend.tools.delete_file import delete_file
from backend.tools.read_paper import read_paper
from tests.part5.conftest import seed_paper


@pytest.fixture(autouse=True)
def clean_loop_state():
    reset_loop_state()
    yield
    reset_loop_state()


@pytest.mark.asyncio
async def test_hil_triggered_on_delete():
    session = Session(session_id="s1", websocket=[])
    call = ToolCall(id="c1", name="delete_file", arguments={"path": "paper.pdf"})

    task = asyncio.create_task(hil_confirmation(call, session=session))
    await asyncio.sleep(0)
    await session.hil_queue.put("confirm")
    await task

    assert json.loads(session.websocket[0])["type"] == "hil_request"


@pytest.mark.asyncio
async def test_hil_cancel_terminates():
    session = Session(session_id="s1", websocket=[])
    call = ToolCall(id="c1", name="delete_file", arguments={"path": "paper.pdf"})

    task = asyncio.create_task(hil_confirmation(call, session=session))
    await asyncio.sleep(0)
    await session.hil_queue.put("cancel")

    with pytest.raises(HookTerminateError):
        await task


@pytest.mark.asyncio
async def test_loop_detector_injects_reflection():
    session = Session(session_id="s1", websocket=[])
    call = ToolCall(id="c1", name="search_papers", arguments={"query": "same"})

    for _ in range(3):
        await detect_repeated_tool_calls(session, [call])

    assert session.messages
    assert "连续 3 次" in session.messages[-1].content


def test_delete_paper_cleans_index(tool_env):
    path = seed_paper(tool_env)

    delete_file(str(path))

    assert tool_env["bm25"].get_paper("paper1") is None
    assert tool_env["chroma"].get_by_metadata({"paper_id": "paper1"})["ids"] == []


def test_paper_not_found_hint(tool_env):
    with pytest.raises(Exception) as exc:
        read_paper("missing")

    assert exc.value.error_code == "PAPER_NOT_FOUND"
    assert "list_papers" in exc.value.hint


def test_paper_not_indexed_hint(tool_env):
    seed_paper(tool_env, status="processing")

    with pytest.raises(Exception) as exc:
        read_paper("paper1")

    assert exc.value.error_code == "PAPER_NOT_INDEXED"
    assert "尚未完成索引" in exc.value.hint
