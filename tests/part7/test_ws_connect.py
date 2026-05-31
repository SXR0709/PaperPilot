from __future__ import annotations

from backend.harness.models import Message
from backend.harness.session import _sessions, clear_sessions


def test_new_session_created_on_ws_connect(client, api_runtime):
    clear_sessions()
    with client.websocket_connect("/chat?session_id=s1"):
        assert api_runtime.session_store.session_exists("s1")
        assert "s1" in _sessions
    clear_sessions()


def test_existing_session_restores_messages(client, api_runtime):
    clear_sessions()
    api_runtime.session_store.create_session("s1")
    api_runtime.session_store.append_message("s1", Message(role="user", content="hello"))

    with client.websocket_connect("/chat?session_id=s1"):
        assert _sessions["s1"].messages == [Message(role="user", content="hello")]
    clear_sessions()
