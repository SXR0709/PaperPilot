"""list_papers tool."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, require_dependency, resolve_path


class ListPapersInput(BaseToolInput):
    path: str = Field(".", description="要列出的目录路径，默认 Workspace 根目录")
    sort_by: str = Field("upload_time_desc", description="排序方式")


def list_papers(path: str = ".", sort_by: str = "upload_time_desc") -> dict:
    bm25 = require_dependency("bm25_index")
    chroma = require_dependency("chroma_store")
    resolved = resolve_path(path)
    if not resolved.exists():
        raise ToolError("PATH_NOT_FOUND", f"路径 {path} 不存在，请检查路径是否正确")
    if not resolved.is_dir():
        raise ToolError("PATH_NOT_FOUND", f"路径 {path} 不是目录，请检查路径是否正确")

    records = bm25.list_papers(sort_by=sort_by)
    filtered = [
        record for record in records if _is_under(Path(record.file_path), resolved)
    ]
    return {
        "path": str(resolved),
        "papers": [
            {
                "paper_id": record.paper_id,
                "filename": record.filename,
                "file_path": record.file_path,
                "upload_time": record.upload_time,
                "size_kb": record.size_kb,
                "indexed": record.status == "ready"
                and _has_indexed_chunks(chroma, record.paper_id),
                "status": record.status,
            }
            for record in filtered
        ],
    }


def _is_under(file_path: Path, root: Path) -> bool:
    resolved_file = file_path.resolve()
    resolved_root = root.resolve()
    try:
        resolved_file.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def _has_indexed_chunks(chroma, paper_id: str) -> bool:
    result = chroma.get_by_metadata({"paper_id": paper_id}, limit=1)
    return bool(result.get("ids"))
