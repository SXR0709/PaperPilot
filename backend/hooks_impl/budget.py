"""Token budget guard hook."""

from __future__ import annotations

import tiktoken

from backend.config import HISTORY_BUDGET
from backend.harness.hooks import HookTerminateError
from backend.harness.models import Message, ToolSchema

_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text or ""))


def estimate_messages_tokens(messages: list[Message]) -> int:
    return sum(count_tokens(message.to_json()) for message in messages)


def estimate_tools_tokens(tools: list[ToolSchema] | None) -> int:
    if not tools:
        return 0
    return sum(count_tokens(str(tool.to_dict())) for tool in tools)


def token_budget_check(
    messages: list[Message],
    tools: list[ToolSchema] | None = None,
    max_tokens: int = HISTORY_BUDGET,
    **_: object,
) -> None:
    total = estimate_messages_tokens(messages) + estimate_tools_tokens(tools)
    if total > max_tokens:
        raise HookTerminateError(
            f"上下文 token 预算超限：{total} > {max_tokens}，请缩短历史或减少工具结果"
        )
