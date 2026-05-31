from __future__ import annotations

import json


def test_new_message_interrupts_running_loop(client):
    with client.websocket_connect("/chat?session_id=s1") as ws:
        ws.send_text(json.dumps({"type": "message", "content": "slow"}))
        ws.send_text(json.dumps({"type": "message", "content": "new"}))
        events = [json.loads(ws.receive_text()) for _ in range(3)]

    assert any(e["type"] == "terminated" and "打断" in e["reason"] for e in events)
    assert any(e["type"] == "thinking" and e["content"] == "thinking:new" for e in events)
