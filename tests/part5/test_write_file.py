from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.tools.write_file import write_file


def test_write_new_and_overwrite(tool_env):
    path = tool_env["workspace"] / "out.txt"

    write_file(str(path), "hello", mode="write")
    assert path.read_text(encoding="utf-8") == "hello"

    write_file(str(path), "new", mode="write")
    assert path.read_text(encoding="utf-8") == "new"


def test_append(tool_env):
    path = tool_env["workspace"] / "out.txt"

    write_file(str(path), "hello", mode="append")
    write_file(str(path), " world", mode="append")

    assert path.read_text(encoding="utf-8") == "hello world"


def test_write_errors(tool_env):
    with pytest.raises(ToolError) as exc:
        write_file("missing/out.txt", "x")
    assert exc.value.error_code == "PARENT_DIR_NOT_FOUND"

    with pytest.raises(ToolError) as exc:
        write_file("out.txt", "")
    assert exc.value.error_code == "EMPTY_CONTENT"
