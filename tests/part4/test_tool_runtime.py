"""Tool runtime tests."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field

from backend.harness.hooks import HookRegistry
from backend.harness.models import ToolCall, ToolFailure, ToolSuccess
from backend.harness.tool_runtime import (
    ToolError,
    clear_registry,
    execute,
    get_all_schemas,
    register,
)


class DemoInput(BaseModel):
    query: str
    top_k: int = 5
    depends_on: list[str] = Field(default_factory=list)


@pytest.fixture(autouse=True)
def clean_registry():
    clear_registry()
    yield
    clear_registry()


def demo_tool(query: str, top_k: int = 5):
    return {"query": query, "top_k": top_k}


def test_register_and_get_all_schemas():
    register(demo_tool, DemoInput, "demo search")

    schemas = get_all_schemas()

    assert len(schemas) == 1
    assert schemas[0].name == "demo_tool"
    assert schemas[0].description == "demo search"
    assert "query" in schemas[0].parameters["properties"]
    assert "depends_on" in schemas[0].parameters["properties"]


@pytest.mark.asyncio
async def test_execute_success_and_excludes_depends_on():
    seen = {}

    def tool(query: str, top_k: int = 5):
        seen.update({"query": query, "top_k": top_k})
        return {"ok": True}

    register(tool, DemoInput, "demo")

    result = await execute(
        ToolCall(
            id="c1",
            name="tool",
            arguments={"query": "RAG", "top_k": 3, "depends_on": ["x"]},
        )
    )

    assert isinstance(result, ToolSuccess)
    assert json.loads(result.content) == {"ok": True}
    assert seen == {"query": "RAG", "top_k": 3}


@pytest.mark.asyncio
async def test_execute_tool_error():
    def failing(query: str, top_k: int = 5):
        raise ToolError("PAPER_NOT_FOUND", "论文不存在")

    register(failing, DemoInput, "demo")

    result = await execute(ToolCall(id="c1", name="failing", arguments={"query": "x"}))

    assert isinstance(result, ToolFailure)
    assert result.error_code == "PAPER_NOT_FOUND"
    assert result.hint == "论文不存在"


@pytest.mark.asyncio
async def test_execute_internal_error():
    def broken(query: str, top_k: int = 5):
        raise RuntimeError("boom")

    register(broken, DemoInput, "demo")

    result = await execute(ToolCall(id="c1", name="broken", arguments={"query": "x"}))

    assert isinstance(result, ToolFailure)
    assert result.error_code == "INTERNAL_ERROR"
    assert "boom" in result.hint


@pytest.mark.asyncio
async def test_execute_invalid_arguments():
    register(demo_tool, DemoInput, "demo")

    result = await execute(
        ToolCall(id="c1", name="demo_tool", arguments={"query": "x", "top_k": "bad"})
    )

    assert isinstance(result, ToolFailure)
    assert result.error_code == "INVALID_ARGUMENTS"
    assert "top_k" in result.hint


@pytest.mark.asyncio
async def test_execute_tool_not_found():
    result = await execute(ToolCall(id="c1", name="missing", arguments={}))

    assert isinstance(result, ToolFailure)
    assert result.error_code == "TOOL_NOT_FOUND"


@pytest.mark.asyncio
async def test_execute_runs_pre_and_post_hooks():
    register(demo_tool, DemoInput, "demo")
    hooks = HookRegistry()
    calls = []
    hooks.register("pre_tool_call", lambda tool_call, **_: calls.append(f"pre:{tool_call.id}"))
    hooks.register(
        "post_tool_call",
        lambda tool_call, result, **_: calls.append(f"post:{tool_call.id}:{type(result).__name__}"),
    )

    await execute(ToolCall(id="c1", name="demo_tool", arguments={"query": "x"}), hooks=hooks)

    assert calls == ["pre:c1", "post:c1:ToolSuccess"]
