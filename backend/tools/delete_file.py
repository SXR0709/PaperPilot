"""delete_file tool."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, require_dependency, resolve_path


class DeleteFileInput(BaseToolInput):
    path: str = Field(..., description="要删除的文件路径")


def delete_file(path: str) -> dict:
    bm25 = require_dependency("bm25_index")
    chroma = require_dependency("chroma_store")
    target = resolve_path(path)
    if not target.exists():
        raise ToolError("FILE_NOT_FOUND", f"文件 {path} 不存在，请确认路径是否正确")
    if target.is_dir():
        raise ToolError("IS_DIRECTORY", f"{path} 是目录而非文件，无法使用此工具删除")

    paper_id = _find_paper_by_path(bm25, target)
    target.unlink()
    index_cleaned = False
    if paper_id:
        chroma.delete_by_paper_id(paper_id)
        bm25.delete_chunks_by_paper(paper_id)
        bm25.delete_paper(paper_id)
        index_cleaned = True

    return {"path": str(target), "status": "deleted", "index_cleaned": index_cleaned}


def _find_paper_by_path(bm25, path: Path) -> str | None:
    resolved = path.resolve()
    for paper in bm25.list_papers():
        if Path(paper.file_path).resolve() == resolved:
            return paper.paper_id
    return None
