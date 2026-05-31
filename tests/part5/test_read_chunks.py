from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.tools.read_chunks import read_chunks
from tests.part5.conftest import seed_paper


def test_read_chunks_returns_full_text_and_not_found(tool_env):
    seed_paper(tool_env)

    result = read_chunks(["paper1__method__1", "missing"])

    assert len(result["chunks"]) == 1
    assert result["chunks"][0]["chunk_id"] == "paper1__method__1"
    assert "[Paper One.pdf > method]" in result["chunks"][0]["content"]
    assert result["not_found"] == ["missing"]


def test_read_chunks_empty_ids(tool_env):
    with pytest.raises(ToolError) as exc:
        read_chunks([])

    assert exc.value.error_code == "EMPTY_CHUNK_IDS"
