"""Trace checks for L2/L3 harness evals."""

from __future__ import annotations

from typing import Any


def count_tool_calls(trace_events: list[dict[str, Any]], tool_name: str) -> int:
    return sum(1 for event in trace_events if event.get("tool_name") == tool_name)


def has_tool_call(trace_events: list[dict[str, Any]], tool_name: str) -> bool:
    return count_tool_calls(trace_events, tool_name) > 0


def tool_order(trace_events: list[dict[str, Any]]) -> list[str]:
    return [
        event["tool_name"]
        for event in trace_events
        if isinstance(event, dict) and event.get("tool_name")
    ]


def contains_ordered_subsequence(sequence: list[str], expected: list[str]) -> bool:
    pos = 0
    for item in sequence:
        if pos < len(expected) and item == expected[pos]:
            pos += 1
    return pos == len(expected)

