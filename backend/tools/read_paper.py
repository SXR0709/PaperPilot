"""read_paper tool."""

from __future__ import annotations

import math

import tiktoken
from pydantic import Field

from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, require_dependency

_ENCODING = tiktoken.get_encoding("cl100k_base")


class ReadPaperInput(BaseToolInput):
    paper_id: str = Field(..., description="要读取的论文 ID")
    section: str = Field("abstract", description="章节名，或 full 读取全文")
    page: int = Field(1, ge=1, description="全文分页页码，从 1 开始")
    page_size: int = Field(4000, ge=1, le=8000, description="每页 token 数，最大 8000")


def read_paper(
    paper_id: str,
    section: str = "abstract",
    page: int = 1,
    page_size: int = 4000,
) -> dict:
    bm25 = require_dependency("bm25_index")
    chroma = require_dependency("chroma_store")
    paper = bm25.get_paper(paper_id)
    if paper is None:
        raise ToolError(
            "PAPER_NOT_FOUND",
            f"论文 {paper_id} 不存在，请先调用 list_papers 确认可用论文",
        )
    if paper.status != "ready":
        raise ToolError(
            "PAPER_NOT_INDEXED",
            f"论文 {paper_id} 尚未完成索引，请稍后重试或重新上传",
        )

    all_chunks = _load_paper_chunks(chroma, paper_id)
    if not all_chunks:
        raise ToolError(
            "PAPER_NOT_INDEXED",
            f"论文 {paper_id} 尚未完成索引，请稍后重试或重新上传",
        )

    available_sections = _available_sections(all_chunks)
    if section == "full":
        content = "\n\n".join(chunk["document"] for chunk in all_chunks)
        pages = _paginate(content, page_size)
        total_pages = max(1, len(pages))
        if page > total_pages:
            page = total_pages
        page_content = pages[page - 1] if pages else ""
        return {
            "paper_id": paper_id,
            "filename": paper.filename,
            "section": "full",
            "content": page_content,
            "token_count": _count_tokens(page_content),
            "page": page,
            "total_pages": total_pages,
            "has_more": page < total_pages,
            "available_sections": available_sections,
        }

    selected = [chunk for chunk in all_chunks if chunk["section"] == section]
    if not selected:
        raise ToolError(
            "SECTION_NOT_FOUND",
            f"该论文没有 {section} 章节，可用章节：{available_sections}",
        )
    content = "\n\n".join(chunk["document"] for chunk in selected)
    return {
        "paper_id": paper_id,
        "filename": paper.filename,
        "section": section,
        "content": content,
        "token_count": _count_tokens(content),
        "available_sections": available_sections,
    }


def _load_paper_chunks(chroma, paper_id: str) -> list[dict]:
    data = chroma.get_by_metadata({"paper_id": paper_id})
    chunks = []
    for idx, chunk_id in enumerate(data.get("ids", [])):
        metadata = data["metadatas"][idx]
        chunks.append(
            {
                "chunk_id": chunk_id,
                "document": data["documents"][idx],
                "metadata": metadata,
                "section": metadata.get("section", ""),
                "chunk_index": int(metadata.get("chunk_index", 0)),
            }
        )
    chunks.sort(key=lambda item: item["chunk_index"])
    return chunks


def _available_sections(chunks: list[dict]) -> list[str]:
    seen = set()
    sections = []
    for chunk in chunks:
        section = chunk["section"]
        if section and section not in seen:
            seen.add(section)
            sections.append(section)
    return sections


def _count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _paginate(text: str, page_size: int) -> list[str]:
    tokens = _ENCODING.encode(text)
    if not tokens:
        return [""]
    total_pages = math.ceil(len(tokens) / page_size)
    return [
        _ENCODING.decode(tokens[i * page_size : (i + 1) * page_size])
        for i in range(total_pages)
    ]
