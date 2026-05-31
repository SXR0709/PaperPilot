"""Register safety and observability hooks."""

from backend.harness.hooks import HookRegistry
from backend.hooks_impl.budget import token_budget_check
from backend.hooks_impl.filters import (
    response_logger,
    result_filter,
    sensitive_filter,
    token_stats,
)
from backend.hooks_impl.hil import hil_confirmation
from backend.hooks_impl.loop_detector import detect_repeated_tool_calls
from backend.hooks_impl.trace import configure_trace, reset_trace_context, trace_end, trace_recorder, trace_start


def register_all_hooks(hooks: HookRegistry, trace_db=None) -> None:
    if trace_db is not None:
        configure_trace(trace_db)
    hooks.register("pre_llm_call", token_budget_check)
    hooks.register("pre_llm_call", sensitive_filter)
    hooks.register("post_llm_call", response_logger)
    hooks.register("post_llm_call", token_stats)
    hooks.register("post_llm_call", trace_recorder)
    hooks.register("post_llm_call", detect_repeated_tool_calls)
    hooks.register("pre_tool_call", hil_confirmation)
    hooks.register("pre_tool_call", trace_start)
    hooks.register("post_tool_call", result_filter)
    hooks.register("post_tool_call", token_stats)
    hooks.register("post_tool_call", trace_end)


__all__ = [
    "configure_trace",
    "register_all_hooks",
    "reset_trace_context",
]
