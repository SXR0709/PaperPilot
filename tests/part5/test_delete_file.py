from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.tools.delete_file import delete_file
from tests.part5.conftest import seed_paper


def test_delete_non_indexed_file(tool_env):
    path = tool_env["workspace"] / "note.txt"
    path.write_text("hello", encoding="utf-8")

    result = delete_file(str(path))

    assert result["status"] == "deleted"
    assert result["index_cleaned"] is False
    assert not path.exists()


def test_delete_indexed_pdf_cleans_indexes(tool_env):
    path = seed_paper(tool_env)

    result = delete_file(str(path))

    assert result["index_cleaned"] is True
    assert tool_env["bm25"].get_paper("paper1") is None
    assert tool_env["bm25"].search("attention") == []
    assert tool_env["chroma"].get_by_metadata({"paper_id": "paper1"})["ids"] == []


def test_delete_file_errors(tool_env):
    with pytest.raises(ToolError) as exc:
        delete_file("missing.txt")
    assert exc.value.error_code == "FILE_NOT_FOUND"

    with pytest.raises(ToolError) as exc:
        delete_file("papers")
    assert exc.value.error_code == "IS_DIRECTORY"
