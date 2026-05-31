"""search_papers tool."""

from __future__ import annotations

import re

from pydantic import Field

from backend.config import MAX_RERANKER_TOP_K, SEARCH_PREVIEW_CHARS
from backend.harness.tool_runtime import ToolError
from backend.tools.base import BaseToolInput, require_dependency


class SearchPapersInput(BaseToolInput):
    query: str = Field(..., description="检索查询语句")
    paper_id: str | None = Field(None, description="限定在某篇论文内检索")
    section: str | None = Field(None, description="限定章节")
    top_k: int = Field(5, ge=1, le=MAX_RERANKER_TOP_K, description="返回结果数量")


def search_papers(
    query: str,
    paper_id: str | None = None,
    section: str | None = None,
    top_k: int = 5,
) -> dict:
    if not query.strip():
        raise ToolError("EMPTY_QUERY", "请提供检索查询语句")

    bm25 = require_dependency("bm25_index")
    pipeline = require_dependency("rag_pipeline")
    if paper_id is not None and bm25.get_paper(paper_id) is None:
        raise ToolError("PAPER_NOT_FOUND", f"论文 {paper_id} 不存在，请先调用 list_papers 确认")

    results = pipeline.search(
        query=query,
        paper_id=paper_id,
        section=section,
        top_k=min(top_k, MAX_RERANKER_TOP_K),
    )
    chunks = []
    for item in results:
        paper = bm25.get_paper(item.paper_id)
        chunks.append(
            {
                "chunk_id": item.chunk_id,
                "paper_id": item.paper_id,
                "filename": paper.filename if paper else "",
                "section": item.section,
                "preview": _preview(item.text),
                "score": item.score,
                "page": item.page,
            }
        )
    response = {"query": query, "total_results": len(chunks), "chunks": chunks}
    if not chunks:
        response["hint"] = "未找到相关内容，可尝试换一个查询词或去掉 section 限制"
    return response


def _preview(text: str) -> str:
    stripped = re.sub(r"^\[[^\]]+\]\s*", "", text.strip())
    return stripped[:SEARCH_PREVIEW_CHARS]
