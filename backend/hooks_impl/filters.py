"""Sensitive data filters and lightweight observability hooks."""

from __future__ import annotations

import logging
import re

from backend.harness.models import Message, ToolFailure, ToolResult, ToolSuccess
from backend.hooks_impl.budget import count_tokens

logger = logging.getLogger(__name__)

SENSITIVE_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)(api[_-]?key|password|passwd|secret)\s*[:=]\s*['\"]?[^'\"\s,;}]+"),
]


def filter_sensitive_text(text: str) -> str:
    filtered = text
    for pattern in SENSITIVE_PATTERNS:
        filtered = pattern.sub(_replacement, filtered)
    return filtered


def sensitive_filter(messages: list[Message], **_: object) -> None:
    for message in messages:
        if message.content:
            message.content = filter_sensitive_text(message.content)
        if message.tool_calls:
            for call in message.tool_calls:
                call.arguments = _filter_value(call.arguments)


def result_filter(result: ToolResult, **_: object) -> None:
    if isinstance(result, ToolSuccess):
        result.content = filter_sensitive_text(result.content)
    elif isinstance(result, ToolFailure):
        result.hint = filter_sensitive_text(result.hint)


def token_stats(session=None, result: ToolResult | None = None, content: str = "", **_: object) -> None:
    if session is None:
        return
    stats = getattr(session, "token_stats", {"tool_output_tokens": 0, "llm_output_tokens": 0})
    if result is not None:
        text = result.content if isinstance(result, ToolSuccess) else result.hint
        stats["tool_output_tokens"] = stats.get("tool_output_tokens", 0) + count_tokens(text)
    if content:
        stats["llm_output_tokens"] = stats.get("llm_output_tokens", 0) + count_tokens(content)
    session.token_stats = stats


def response_logger(content: str = "", tool_calls=None, **_: object) -> None:
    logger.info(
        "LLM response: content_chars=%d tool_calls=%d",
        len(content or ""),
        len(tool_calls or []),
    )


def _replacement(match: re.Match) -> str:
    text = match.group(0)
    if "=" in text:
        return text.split("=", 1)[0] + "=[FILTERED]"
    if ":" in text:
        return text.split(":", 1)[0] + ": [FILTERED]"
    return "[FILTERED]"


def _filter_value(value):
    if isinstance(value, str):
        return filter_sensitive_text(value)
    if isinstance(value, dict):
        return {k: _filter_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_filter_value(v) for v in value]
    return value
