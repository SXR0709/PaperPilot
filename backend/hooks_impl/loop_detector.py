"""Repeated tool-call loop detector."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from backend.config import LOOP_DETECT_WINDOW
from backend.harness.events import LoopWarningEvent
from backend.harness.models import Message, ToolCall

REFLECTION_MESSAGE = (
    "你已连续 3 次执行相同操作且结果相同，当前思路可能无效。\n"
    "请重新评估：是否需要换工具、换查询词，或这个任务无法完成需要告知用户。"
)

_signatures: dict[str, list[str]] = defaultdict(list)


def reset_loop_state() -> None:
    _signatures.clear()


async def detect_repeated_tool_calls(
    session,
    tool_calls: list[ToolCall] | None = None,
    window: int = LOOP_DETECT_WINDOW,
    **_: object,
) -> None:
    if not tool_calls:
        return
    signature = _signature(tool_calls)
    history = _signatures[session.session_id]
    history.append(signature)
    if len(history) < window:
        return
    if len(set(history[-window:])) != 1:
        return

    reflection = Message(role="system", content=REFLECTION_MESSAGE)
    session.messages.append(reflection)
    await session.send_event(LoopWarningEvent(message=REFLECTION_MESSAGE))


def _signature(tool_calls: list[ToolCall]) -> str:
    payload = [
        {
            "name": call.name,
            "arguments": call.arguments,
        }
        for call in tool_calls
    ]
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()
