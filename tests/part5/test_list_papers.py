from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.tools.list_papers import list_papers
from tests.part5.conftest import seed_paper


def test_list_papers_empty(tool_env):
    result = list_papers(path="papers")

    assert result["papers"] == []


def test_list_papers_filters_path_and_reports_indexed(tool_env):
    seed_paper(tool_env, "p1", "A.pdf")
    other_dir = tool_env["workspace"] / "other"
    other_dir.mkdir()
    other_path = other_dir / "B.pdf"
    other_path.write_text("x", encoding="utf-8")

    result = list_papers(path="papers")

    assert len(result["papers"]) == 1
    assert result["papers"][0]["paper_id"] == "p1"
    assert result["papers"][0]["indexed"] is True


def test_list_papers_path_not_found(tool_env):
    with pytest.raises(ToolError) as exc:
        list_papers(path="missing")

    assert exc.value.error_code == "PATH_NOT_FOUND"
