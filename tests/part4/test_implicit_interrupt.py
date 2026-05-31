"""Implicit interrupt behavior at session level."""

from __future__ import annotations

import pytest

from backend.harness.session import clear_sessions, get_session, on_connect, on_disconnect


@pytest.fixture(autouse=True)
def clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


@pytest.mark.asyncio
async def test_new_message_can_stop_existing_loop_session():
    old_session = await on_connect([], "s1")

    await on_disconnect("s1")
    new_session = await on_connect([], "s1")

    assert old_session.stop_requested is True
    assert new_session.stop_requested is False
    assert get_session("s1") is new_session
