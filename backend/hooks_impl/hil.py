"""Human-in-the-loop confirmation hook."""

from __future__ import annotations

from pathlib import Path

from backend.harness.events import HILRequestEvent
from backend.harness.hooks import HookTerminateError
from backend.harness.models import ToolCall

HIL_REQUIRED_TOOLS = {"move_file", "create_folder", "delete_file", "write_file"}


async def hil_confirmation(tool_call: ToolCall, session=None, **_: object) -> None:
    if tool_call.name not in HIL_REQUIRED_TOOLS:
        return
    if session is None:
        raise HookTerminateError("需要用户确认，但当前会话不可用")

    async with session.interaction_lock:
        description = build_hil_description(tool_call.name, tool_call.arguments)
        await session.send_event(
            HILRequestEvent(
                call_id=tool_call.id,
                tool_name=tool_call.name,
                description=description,
            )
        )
        response = await session.hil_queue.get()
        action = response.get("action") if isinstance(response, dict) else response
        if action != "confirm":
            raise HookTerminateError("用户取消了操作")


def build_hil_description(tool_name: str, arguments: dict) -> str:
    if tool_name == "delete_file":
        return (
            f"即将删除 {arguments.get('path', '')}，同时会从知识库移除该论文所有索引，"
            "不可撤销"
        )
    if tool_name == "move_file":
        return f"即将将 {arguments.get('src', '')} 移动到 {arguments.get('dst', '')}"
    if tool_name == "create_folder":
        return f"即将创建文件夹 {arguments.get('path', '')}"
    if tool_name == "write_file":
        path = arguments.get("path", "")
        mode = arguments.get("mode", "write")
        if mode == "append":
            return f"即将向 {path} 追加内容"
        if Path(path).exists():
            return f"即将覆盖已有文件 {path}，此操作不可撤销"
        return f"即将创建新文件 {path}"
    return f"即将执行 {tool_name}"
