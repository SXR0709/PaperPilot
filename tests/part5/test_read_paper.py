from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.tools.read_paper import read_paper
from tests.part5.conftest import seed_paper


def test_read_default_abstract(tool_env):
    seed_paper(tool_env)

    result = read_paper("paper1")

    assert result["section"] == "abstract"
    assert "abstract content" in result["content"]
    assert "abstract" in result["available_sections"]


def test_read_specific_section(tool_env):
    seed_paper(tool_env)

    result = read_paper("paper1", section="method")

    assert "method content" in result["content"]
    assert result["content"].count("[Paper One.pdf > method]") == 2


def test_read_full_paginated(tool_env):
    seed_paper(tool_env)

    page1 = read_paper("paper1", section="full", page=1, page_size=20)

    assert page1["has_more"] is True
    assert page1["total_pages"] > 1
    last = read_paper("paper1", section="full", page=page1["total_pages"], page_size=20)
    assert last["has_more"] is False


def test_read_paper_not_found(tool_env):
    with pytest.raises(ToolError) as exc:
        read_paper("missing")

    assert exc.value.error_code == "PAPER_NOT_FOUND"


def test_read_paper_not_indexed(tool_env):
    seed_paper(tool_env, status="processing")

    with pytest.raises(ToolError) as exc:
        read_paper("paper1")

    assert exc.value.error_code == "PAPER_NOT_INDEXED"


def test_section_not_found(tool_env):
    seed_paper(tool_env)

    with pytest.raises(ToolError) as exc:
        read_paper("paper1", section="conclusion")

    assert exc.value.error_code == "SECTION_NOT_FOUND"
    assert "available" not in exc.value.hint.lower()
