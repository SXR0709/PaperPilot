"""create_folder tool."""

from __future__ import annotations

from pydantic import Field

from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, resolve_path


class CreateFolderInput(BaseToolInput):
    path: str = Field(..., description="要创建的文件夹路径")


def create_folder(path: str) -> dict:
    folder = resolve_path(path)
    if folder.exists():
        raise ToolError("FOLDER_ALREADY_EXISTS", f"文件夹 {path} 已存在，无需重复创建")
    if not folder.parent.exists():
        raise ToolError("PARENT_DIR_NOT_FOUND", f"父目录不存在，请先创建 {folder.parent}")
    folder.mkdir()
    return {"path": str(folder), "status": "created"}
