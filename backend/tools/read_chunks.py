"""read_chunks tool."""

from __future__ import annotations

from pydantic import Field

from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, require_dependency


class ReadChunksInput(BaseToolInput):
    chunk_ids: list[str] = Field(..., description="要读取的 chunk_id 列表")


def read_chunks(chunk_ids: list[str]) -> dict:
    if not chunk_ids:
        raise ToolError("EMPTY_CHUNK_IDS", "chunk_ids 不能为空")

    chroma = require_dependency("chroma_store")
    bm25 = require_dependency("bm25_index")
    data = chroma.get_by_ids(chunk_ids)
    found = {}
    for idx, chunk_id in enumerate(data.get("ids", [])):
        meta = data["metadatas"][idx]
        paper = bm25.get_paper(meta.get("paper_id", ""))
        found[chunk_id] = {
            "chunk_id": chunk_id,
            "paper_id": meta.get("paper_id", ""),
            "filename": paper.filename if paper else "",
            "section": meta.get("section", ""),
            "content": data["documents"][idx],
            "page": meta.get("page", 1),
        }

    return {
        "chunks": [found[cid] for cid in chunk_ids if cid in found],
        "not_found": [cid for cid in chunk_ids if cid not in found],
    }
