"""Hook registry for LLM and tool execution boundaries."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any


class HookTerminateError(Exception):
    """Raised by hooks to terminate the current agent loop cleanly."""


class HookRegistry:
    VALID_HOOKS = {
        "pre_llm_call",
        "post_llm_call",
        "pre_tool_call",
        "post_tool_call",
    }

    def __init__(self):
        self.pre_llm_call: list[Callable[..., Any]] = []
        self.post_llm_call: list[Callable[..., Any]] = []
        self.pre_tool_call: list[Callable[..., Any]] = []
        self.post_tool_call: list[Callable[..., Any]] = []

    def register(self, hook_name: str, fn: Callable[..., Any]) -> None:
        if hook_name not in self.VALID_HOOKS:
            raise ValueError(f"Unknown hook: {hook_name}")
        getattr(self, hook_name).append(fn)

    async def run(self, hook_name: str, **kwargs: Any) -> None:
        if hook_name not in self.VALID_HOOKS:
            raise ValueError(f"Unknown hook: {hook_name}")
        for fn in getattr(self, hook_name):
            result = fn(**kwargs)
            if inspect.isawaitable(result):
                await result


default_hooks = HookRegistry()
