"""write_file tool."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, resolve_path


class WriteFileInput(BaseToolInput):
    path: str = Field(..., description="目标文件路径")
    content: str = Field(..., description="要写入的内容")
    mode: Literal["write", "append"] = Field("write", description="写入模式")


def write_file(path: str, content: str, mode: str = "write") -> dict:
    if content == "":
        raise ToolError("EMPTY_CONTENT", "写入内容不能为空")
    target = resolve_path(path)
    if not target.parent.exists():
        raise ToolError("PARENT_DIR_NOT_FOUND", "父目录不存在，请先调用 create_folder 创建目录")

    file_mode = "a" if mode == "append" else "w"
    with open(target, file_mode, encoding="utf-8") as f:
        written = f.write(content)

    return {
        "path": str(target),
        "mode": mode,
        "bytes_written": len(content.encode("utf-8")),
        "chars_written": written,
        "status": "written",
    }
