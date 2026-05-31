from __future__ import annotations

import json


def test_ws_message_receives_thinking_and_final_answer(client):
    with client.websocket_connect("/chat?session_id=s1") as ws:
        ws.send_text(json.dumps({"type": "message", "content": "hello"}))
        first = json.loads(ws.receive_text())
        second = json.loads(ws.receive_text())

    assert first["type"] == "thinking"
    assert second == {"type": "final_answer", "content": "answer:hello"}


def test_ws_stop_receives_terminated(client):
    with client.websocket_connect("/chat?session_id=s1") as ws:
        ws.send_text(json.dumps({"type": "stop"}))
        event = json.loads(ws.receive_text())

    assert event == {"type": "terminated", "reason": "用户手动停止"}


def test_ws_hil_and_ask_user_responses_enqueue(client):
    with client.websocket_connect("/chat?session_id=s1") as ws:
        ws.send_text(json.dumps({"type": "hil_response", "action": "confirm"}))
        ws.send_text(json.dumps({"type": "ask_user_response", "content": "answer"}))
        # No direct event expected; this smoke test ensures protocol accepts both.
