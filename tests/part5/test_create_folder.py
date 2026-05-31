from __future__ import annotations

import pytest

from backend.harness.tool_runtime import ToolError
from backend.tools.create_folder import create_folder


def test_create_folder(tool_env):
    target = tool_env["workspace"] / "new_folder"

    result = create_folder(str(target))

    assert result["status"] == "created"
    assert target.is_dir()


def test_create_folder_errors(tool_env):
    with pytest.raises(ToolError) as exc:
        create_folder("papers")
    assert exc.value.error_code == "FOLDER_ALREADY_EXISTS"

    with pytest.raises(ToolError) as exc:
        create_folder("missing/child")
    assert exc.value.error_code == "PARENT_DIR_NOT_FOUND"
