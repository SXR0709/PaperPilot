"""Scheduler dependency tests."""

from __future__ import annotations

import asyncio

import pytest

from backend.harness.models import ToolCall, ToolFailure, ToolSuccess
from backend.harness.scheduler import Scheduler, build_batches, verify_parent


def call(call_id: str, depends_on=None) -> ToolCall:
    return ToolCall(
        id=call_id,
        name="tool",
        arguments={"depends_on": depends_on or []},
    )


def test_verify_parent_drops_unknown_dependencies():
    sanitized = verify_parent([call("c1"), call("c2", ["c1", "c99"])])

    assert sanitized[1].arguments["depends_on"] == ["c1"]


def test_build_batches_parallel_and_serial():
    batches = build_batches(verify_parent([call("c1"), call("c2"), call("c3", ["c1", "c2"])]))

    assert [[c.id for c in batch] for batch in batches] == [["c1", "c2"], ["c3"]]


@pytest.mark.asyncio
async def test_schedule_executes_batches_and_preserves_original_result_order():
    execution_order = []

    async def executor(tool_call: ToolCall):
        execution_order.append(tool_call.id)
        return ToolSuccess(tool_call.id, tool_call.id)

    scheduler = Scheduler(executor=executor)
    results = await scheduler.schedule([call("c1"), call("c2", ["c1"]), call("c3")])

    assert [r.tool_call_id for r in results] == ["c1", "c2", "c3"]
    assert execution_order[0] in {"c1", "c3"}
    assert execution_order.index("c2") > execution_order.index("c1")


@pytest.mark.asyncio
async def test_schedule_detects_cycle_and_executes_nothing():
    executed = []

    async def executor(tool_call: ToolCall):
        executed.append(tool_call.id)
        return ToolSuccess(tool_call.id, "ok")

    scheduler = Scheduler(executor=executor)
    results = await scheduler.schedule([call("c1", ["c2"]), call("c2", ["c1"])])

    assert executed == []
    assert all(isinstance(r, ToolFailure) for r in results)
    assert {r.error_code for r in results} == {"CIRCULAR_DEPENDENCY"}


@pytest.mark.asyncio
async def test_failure_does_not_block_same_batch_or_later_batches():
    async def executor(tool_call: ToolCall):
        if tool_call.id == "c1":
            return ToolFailure("c1", "FAIL", "failed")
        return ToolSuccess(tool_call.id, "ok")

    scheduler = Scheduler(executor=executor)
    results = await scheduler.schedule([call("c1"), call("c2"), call("c3", ["c1"])])

    assert [r.tool_call_id for r in results] == ["c1", "c2", "c3"]
    assert isinstance(results[0], ToolFailure)
    assert isinstance(results[1], ToolSuccess)
    assert isinstance(results[2], ToolSuccess)


@pytest.mark.asyncio
async def test_batch_members_start_concurrently():
    starts = {}

    async def executor(tool_call: ToolCall):
        starts[tool_call.id] = asyncio.get_running_loop().time()
        await asyncio.sleep(0.01)
        return ToolSuccess(tool_call.id, "ok")

    scheduler = Scheduler(executor=executor)
    await scheduler.schedule([call("c1"), call("c2")])

    assert abs(starts["c1"] - starts["c2"]) < 0.01
