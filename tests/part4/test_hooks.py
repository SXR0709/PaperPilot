"""HookRegistry tests."""

from __future__ import annotations

import pytest

from backend.harness.hooks import HookRegistry, HookTerminateError


@pytest.mark.asyncio
async def test_run_calls_hooks_in_order():
    hooks = HookRegistry()
    calls = []

    hooks.register("pre_llm_call", lambda **_: calls.append("a"))

    async def second(**_):
        calls.append("b")

    hooks.register("pre_llm_call", second)

    await hooks.run("pre_llm_call", value=1)

    assert calls == ["a", "b"]


@pytest.mark.asyncio
async def test_terminate_stops_later_hooks():
    hooks = HookRegistry()
    calls = []

    hooks.register("pre_tool_call", lambda **_: calls.append("first"))

    def stop(**_):
        calls.append("stop")
        raise HookTerminateError("cancelled")

    hooks.register("pre_tool_call", stop)
    hooks.register("pre_tool_call", lambda **_: calls.append("never"))

    with pytest.raises(HookTerminateError):
        await hooks.run("pre_tool_call")

    assert calls == ["first", "stop"]


@pytest.mark.asyncio
async def test_empty_hook_list_is_noop():
    hooks = HookRegistry()
    await hooks.run("post_llm_call")
