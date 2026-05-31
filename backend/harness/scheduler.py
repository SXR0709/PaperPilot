"""Tool-call dependency scheduler."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from backend.harness.models import ToolCall, ToolFailure, ToolResult
from backend.harness import tool_runtime

ToolExecutor = Callable[[ToolCall], Awaitable[ToolResult]]
ToolCallback = Callable[[ToolCall], Awaitable[None]]
ToolEndCallback = Callable[[ToolCall, ToolResult], Awaitable[None]]


class Scheduler:
    def __init__(self, executor: ToolExecutor | None = None):
        self.executor = executor or tool_runtime.execute

    async def schedule(
        self,
        tool_calls: list[ToolCall],
        on_tool_start: ToolCallback | None = None,
        on_tool_end: ToolEndCallback | None = None,
        **executor_kwargs: Any,
    ) -> list[ToolResult]:
        sanitized = verify_parent(tool_calls)
        cycle = find_cycle(sanitized)
        if cycle:
            hint = "检测到循环依赖：" + " -> ".join(cycle)
            return [
                ToolFailure(
                    tool_call_id=call.id,
                    error_code="CIRCULAR_DEPENDENCY",
                    hint=hint,
                )
                for call in sanitized
            ]

        batches = build_batches(sanitized)
        result_by_id: dict[str, ToolResult] = {}
        for batch in batches:
            batch_results = await asyncio.gather(
                *[
                    self._execute_one(call, on_tool_start, on_tool_end, **executor_kwargs)
                    for call in batch
                ]
            )
            for call, result in zip(batch, batch_results):
                result_by_id[call.id] = result

        return [result_by_id[call.id] for call in sanitized]

    async def _execute_one(
        self,
        tool_call: ToolCall,
        on_tool_start: ToolCallback | None,
        on_tool_end: ToolEndCallback | None,
        **executor_kwargs: Any,
    ) -> ToolResult:
        if on_tool_start:
            await on_tool_start(tool_call)
        maybe_result = self.executor(tool_call, **executor_kwargs)
        if inspect.isawaitable(maybe_result):
            result = await maybe_result
        else:
            result = maybe_result
        if on_tool_end:
            await on_tool_end(tool_call, result)
        return result


def verify_parent(tool_calls: list[ToolCall]) -> list[ToolCall]:
    known_ids = {call.id for call in tool_calls}
    sanitized: list[ToolCall] = []
    for call in tool_calls:
        depends_on = call.arguments.get("depends_on", [])
        if not isinstance(depends_on, list):
            depends_on = []
        clean = [dep for dep in depends_on if dep in known_ids and dep != call.id]
        arguments = dict(call.arguments)
        arguments["depends_on"] = clean
        sanitized.append(replace(call, arguments=arguments))
    return sanitized


def find_cycle(tool_calls: list[ToolCall]) -> list[str] | None:
    deps = {call.id: list(call.arguments.get("depends_on", [])) for call in tool_calls}
    visiting: set[str] = set()
    visited: set[str] = set()
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        visiting.add(node)
        stack.append(node)
        for dep in deps.get(node, []):
            if dep in visited:
                continue
            if dep in visiting:
                start = stack.index(dep)
                return stack[start:] + [dep]
            cycle = dfs(dep)
            if cycle:
                return cycle
        stack.pop()
        visiting.remove(node)
        visited.add(node)
        return None

    for call in tool_calls:
        if call.id not in visited:
            cycle = dfs(call.id)
            if cycle:
                return cycle
    return None


def build_batches(tool_calls: list[ToolCall]) -> list[list[ToolCall]]:
    remaining: dict[str, set[str]] = {
        call.id: set(call.arguments.get("depends_on", [])) for call in tool_calls
    }
    call_by_id = {call.id: call for call in tool_calls}
    batches: list[list[ToolCall]] = []

    while remaining:
        ready_ids = [call_id for call_id, deps in remaining.items() if not deps]
        if not ready_ids:
            raise ValueError("Cannot build batches for cyclic dependency graph")
        batches.append([call_by_id[call_id] for call_id in ready_ids])
        for call_id in ready_ids:
            remaining.pop(call_id)
        for deps in remaining.values():
            deps.difference_update(ready_ids)

    return batches
