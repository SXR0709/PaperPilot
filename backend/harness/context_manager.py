"""Context assembly and hard history compression."""

from __future__ import annotations

from typing import Any

import tiktoken

from backend.config import COMPRESSION_THRESHOLD, HISTORY_BUDGET
from backend.harness.models import Message, ToolSchema
from backend.harness.session import Session
from backend.llm.system_prompt import (
    build_question_restatement,
    build_system_message,
    build_workspace_injection,
)


class ContextManager:
    def __init__(
        self,
        qwen_client: Any | None = None,
        history_budget: int = HISTORY_BUDGET,
        compression_threshold: float = COMPRESSION_THRESHOLD,
    ):
        self.qwen_client = qwen_client
        self.history_budget = history_budget
        self.compression_threshold = compression_threshold
        self._encoding = tiktoken.get_encoding("cl100k_base")

    async def assemble_context(
        self,
        session: Session,
        rewritten_question: str,
        tools: list[ToolSchema] | None = None,
        papers: list[Any] | None = None,
        focused_papers: list[dict[str, str]] | None = None,
    ) -> list[Message]:
        recent_messages = await self._recent_or_compressed_messages(session)
        recent_messages = _sanitize_tool_messages(recent_messages)
        return [
            build_system_message(),
            build_workspace_injection(papers or [], session.reading_in_progress),
            *_build_focused_paper_messages(focused_papers or []),
            *recent_messages,
            build_question_restatement(rewritten_question),
        ]

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text))

    def message_tokens(self, message: Message) -> int:
        return self.count_tokens(message.to_json())

    def messages_tokens(self, messages: list[Message]) -> int:
        return sum(self.message_tokens(message) for message in messages)

    async def _recent_or_compressed_messages(self, session: Session) -> list[Message]:
        messages = session.messages
        total_tokens = self.messages_tokens(messages)
        threshold_tokens = int(self.history_budget * self.compression_threshold)
        if total_tokens <= threshold_tokens:
            return messages

        recent_budget = max(1, int(threshold_tokens * 0.8))

        # Step 1: find the split by token budget with a backward scan.
        recent_tokens = 0
        raw_split = 0
        for idx in range(len(messages) - 1, -1, -1):
            token_count = self.message_tokens(messages[idx])
            if idx < len(messages) - 1 and recent_tokens + token_count > recent_budget:
                raw_split = idx + 1
                break
            recent_tokens += token_count

        # Step 2: snap forward to the nearest user-message boundary so we do not
        # cut through an assistant(tool_calls) -> tool-result sequence.
        old_count = raw_split
        for i in range(raw_split, len(messages)):
            if messages[i].role == "user":
                old_count = i
                break

        if old_count <= 0:
            return messages

        to_summarize = messages[:old_count]
        if len(to_summarize) == 1 and _is_history_summary(to_summarize[0]):
            return messages

        summary = await self._compress_messages(to_summarize)
        session.messages = [summary, *messages[old_count:]]
        return session.messages

    async def _compress_messages(self, messages: list[Message]) -> Message:
        payload = "\n".join(message.to_json() for message in messages)
        if self.qwen_client is None:
            summary = f"已压缩 {len(messages)} 条历史消息。"
        else:
            summary = await self.qwen_client.complete(
                system="你是对话历史压缩器。请保留用户目标、已完成动作、关键结论和未解决问题。",
                user=payload,
                max_tokens=512,
            )
            if not summary:
                summary = f"已压缩 {len(messages)} 条历史消息。"
        return Message(role="assistant", content=f"## 历史摘要\n{summary}")


def _sanitize_tool_messages(messages: list[Message]) -> list[Message]:
    result: list[Message] = []
    active_tool_ids: set[str] = set()
    for msg in messages:
        if msg.role == "assistant" and msg.tool_calls:
            active_tool_ids = {tc.id for tc in msg.tool_calls}
            result.append(msg)
        elif msg.role == "tool":
            if msg.tool_call_id and msg.tool_call_id in active_tool_ids:
                result.append(msg)
        else:
            active_tool_ids = set()
            result.append(msg)
    return result


def _is_history_summary(message: Message) -> bool:
    return message.role == "assistant" and (message.content or "").startswith("## 历史摘要")


def _build_focused_paper_messages(focused_papers: list[dict[str, str]]) -> list[Message]:
    if not focused_papers:
        return []
    lines = [
        "## 当前消息关注论文",
        "用户在当前消息中通过 @ 明确指定了以下论文。该信息仅用于理解当前问题，不是长期会话状态。",
    ]
    for paper in focused_papers:
        filename = paper.get("filename", "")
        paper_id = paper.get("paper_id", "")
        lines.append(f"- paper_id: {paper_id}; filename: {filename}")
    return [Message(role="user", content="\n".join(lines))]
