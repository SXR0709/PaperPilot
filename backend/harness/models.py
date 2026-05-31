"""核心数据模型。设计文档 §3.5。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, d: dict) -> ToolCall:
        return cls(id=d["id"], name=d["name"], arguments=d["arguments"])


@dataclass
class Message:
    role: str  # "user" | "assistant" | "tool" | "system"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            d["content"] = self.content
        if self.tool_calls is not None:
            d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Message:
        tool_calls = None
        if "tool_calls" in d and d["tool_calls"] is not None:
            tool_calls = [ToolCall.from_dict(tc) for tc in d["tool_calls"]]
        return cls(
            role=d["role"],
            content=d.get("content"),
            tool_calls=tool_calls,
            tool_call_id=d.get("tool_call_id"),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> Message:
        return cls.from_dict(json.loads(s))


@dataclass
class ToolSchema:
    name: str
    description: str
    parameters: dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class ChatResponse:
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass
class ChatChunk:
    content: str | None = None
    reasoning_content: str | None = None
    tool_call: ToolCall | None = None
    is_done: bool = False


@dataclass
class ToolSuccess:
    tool_call_id: str
    content: str

    def to_message(self) -> Message:
        return Message(role="tool", content=self.content, tool_call_id=self.tool_call_id)


@dataclass
class ToolFailure:
    tool_call_id: str
    error_code: str
    hint: str

    def to_message(self) -> Message:
        payload = json.dumps(
            {"error": self.error_code, "hint": self.hint}, ensure_ascii=False
        )
        return Message(role="tool", content=payload, tool_call_id=self.tool_call_id)


ToolResult = ToolSuccess | ToolFailure
