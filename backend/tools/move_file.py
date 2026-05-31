"""move_file tool."""

from __future__ import annotations

import shutil
from pathlib import Path

from pydantic import Field

from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, require_dependency, resolve_path


class MoveFileInput(BaseToolInput):
    src: str = Field(..., description="源文件路径")
    dst: str = Field(..., description="目标文件路径，含文件名")


def move_file(src: str, dst: str) -> dict:
    bm25 = require_dependency("bm25_index")
    chroma = require_dependency("chroma_store")
    src_path = resolve_path(src)
    dst_path = resolve_path(dst)
    if not src_path.exists() or not src_path.is_file():
        raise ToolError("SRC_NOT_FOUND", f"源文件 {src} 不存在，请确认路径是否正确")
    if not dst_path.parent.exists():
        raise ToolError("DST_DIR_NOT_FOUND", "目标目录不存在，请先调用 create_folder 创建目录")
    if dst_path.exists():
        raise ToolError("FILE_ALREADY_EXISTS", f"目标路径 {dst} 已有同名文件，请换一个目标文件名重试")

    paper_id = _find_paper_by_path(bm25, src_path)
    shutil.move(str(src_path), str(dst_path))

    if paper_id:
        bm25.update_paper_path(paper_id, str(dst_path))
        _update_chroma_path(chroma, paper_id, dst_path)

    return {"src": str(src_path), "dst": str(dst_path), "status": "moved"}


def _find_paper_by_path(bm25, path: Path) -> str | None:
    resolved = path.resolve()
    for paper in bm25.list_papers():
        if Path(paper.file_path).resolve() == resolved:
            return paper.paper_id
    return None


def _update_chroma_path(chroma, paper_id: str, dst_path: Path) -> None:
    data = chroma.get_by_metadata({"paper_id": paper_id})
    ids = data.get("ids", [])
    if not ids:
        return
    metadatas = []
    for meta in data["metadatas"]:
        updated = dict(meta)
        updated["file_path"] = str(dst_path)
        updated["filename"] = dst_path.name
        metadatas.append(updated)
    chroma.update_metadata(ids, metadatas)
