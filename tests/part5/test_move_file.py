from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.tools.move_file import move_file
from tests.part5.conftest import seed_paper


def test_move_file_normal(tool_env):
    src = tool_env["workspace"] / "note.txt"
    src.write_text("hello", encoding="utf-8")
    dst = tool_env["workspace"] / "moved.txt"

    result = move_file(str(src), str(dst))

    assert result["status"] == "moved"
    assert not src.exists()
    assert dst.read_text(encoding="utf-8") == "hello"


def test_move_file_errors(tool_env):
    with pytest.raises(ToolError) as exc:
        move_file("missing.txt", "x.txt")
    assert exc.value.error_code == "SRC_NOT_FOUND"

    src = tool_env["workspace"] / "note.txt"
    src.write_text("hello", encoding="utf-8")
    with pytest.raises(ToolError) as exc:
        move_file(str(src), "missing_dir/x.txt")
    assert exc.value.error_code == "DST_DIR_NOT_FOUND"

    dst = tool_env["workspace"] / "exists.txt"
    dst.write_text("old", encoding="utf-8")
    with pytest.raises(ToolError) as exc:
        move_file(str(src), str(dst))
    assert exc.value.error_code == "FILE_ALREADY_EXISTS"


def test_move_indexed_pdf_updates_metadata(tool_env):
    src = seed_paper(tool_env)
    dst = tool_env["papers_dir"] / "Moved.pdf"

    move_file(str(src), str(dst))

    assert tool_env["bm25"].get_paper("paper1").file_path == str(dst)
    data = tool_env["chroma"].get_by_metadata({"paper_id": "paper1"}, limit=1)
    assert data["metadatas"][0]["file_path"] == str(dst)
    assert data["metadatas"][0]["filename"] == "Moved.pdf"
