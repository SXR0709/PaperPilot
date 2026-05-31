from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.knowledge.rag_pipeline import RankedChunk
from backend.tools import configure_tools
from backend.tools.search_papers import search_papers
from tests.part5.conftest import seed_paper


class FakePipeline:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return self.results[: kwargs.get("top_k", 5)]


def test_search_returns_preview_without_header(tool_env):
    seed_paper(tool_env)
    pipeline = FakePipeline(
        [
            RankedChunk(
                chunk_id="paper1__method__0",
                paper_id="paper1",
                section="method",
                text="[Paper One.pdf > method] " + "x" * 150,
                score=0.9,
                page=2,
            )
        ]
    )
    configure_tools(rag_pipeline=pipeline)

    result = search_papers("attention", top_k=1)

    assert result["total_results"] == 1
    chunk = result["chunks"][0]
    assert chunk["content"] == "x" * 100
    assert chunk["filename"] == "Paper One.pdf"
    assert pipeline.calls[0]["top_k"] == 1


def test_search_empty_query(tool_env):
    configure_tools(rag_pipeline=FakePipeline([]))

    with pytest.raises(ToolError) as exc:
        search_papers("   ")

    assert exc.value.error_code == "EMPTY_QUERY"


def test_search_paper_not_found(tool_env):
    configure_tools(rag_pipeline=FakePipeline([]))

    with pytest.raises(ToolError) as exc:
        search_papers("query", paper_id="missing")

    assert exc.value.error_code == "PAPER_NOT_FOUND"


def test_search_no_results_returns_hint(tool_env):
    configure_tools(rag_pipeline=FakePipeline([]))

    result = search_papers("query")

    assert result["chunks"] == []
    assert "hint" in result
