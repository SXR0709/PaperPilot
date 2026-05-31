from __future__ import annotations

from backend.harness.tool_runtime import clear_registry, get_all_schemas
from backend.tools import register_all_tools


def test_register_all_tools_has_nine_schemas_with_depends_on():
    clear_registry()
    try:
        register_all_tools()
        schemas = get_all_schemas()
        assert len(schemas) == 9
        names = {schema.name for schema in schemas}
        assert names == {
            "list_papers",
            "read_paper",
            "search_papers",
            "read_chunks",
            "move_file",
            "create_folder",
            "delete_file",
            "write_file",
            "ask_user",
        }
        assert all("depends_on" in schema.parameters["properties"] for schema in schemas)
    finally:
        clear_registry()
