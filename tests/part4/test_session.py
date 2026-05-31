"""Session registry tests."""

from __future__ import annotations

import json

import pytest

from backend.harness.events import ThinkingEvent
from backend.harness.session import _sessions, clear_sessions, get_session, on_connect, on_disconnect


@pytest.fixture(autouse=True)
def clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


@pytest.mark.asyncio
async def test_on_connect_registers_session():
    ws = []
    session = await on_connect(ws, "s1")

    assert session.session_id == "s1"
    assert get_session("s1") is session
    assert _sessions["s1"] is session


@pytest.mark.asyncio
async def test_on_disconnect_marks_stop_and_removes_session():
    session = await on_connect([], "s1")

    await on_disconnect("s1")

    assert session.stop_requested is True
    assert get_session("s1") is None


@pytest.mark.asyncio
async def test_send_event_to_list_websocket():
    ws = []
    session = await on_connect(ws, "s1")

    await session.send_event(ThinkingEvent(content="hello"))

    assert json.loads(ws[0]) == {"type": "thinking", "content": "hello"}
