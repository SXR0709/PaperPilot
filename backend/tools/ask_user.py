"""ask_user tool."""

from __future__ import annotations

from pydantic import Field

from backend.harness.events import AskUserRequestEvent
from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, require_dependency


class AskUserInput(BaseToolInput):
    question: str = Field(..., description="向用户提出的清晰具体问题")


async def ask_user(question: str) -> dict:
    if not question.strip():
        raise ToolError("EMPTY_QUESTION", "问题不能为空")
    session = require_dependency("session")
    async with session.interaction_lock:
        await session.send_event(AskUserRequestEvent(call_id="ask_user", question=question))
        answer = await session.hil_queue.get()
    if isinstance(answer, dict):
        answer = answer.get("content") or answer.get("answer") or ""
    return {"question": question, "answer": str(answer)}
