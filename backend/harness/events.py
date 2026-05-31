"""WebSocket 事件系统。设计文档 §3.2 事件 JSON Schema。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ThinkingEvent:
    content: str
    type: str = field(default="thinking", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {"type": self.type, "content": self.content}, ensure_ascii=False
        )


@dataclass
class ToolCallStartEvent:
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    depends_on: list[str] = field(default_factory=list)
    type: str = field(default="tool_call_start", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "call_id": self.call_id,
                "tool_name": self.tool_name,
                "arguments": self.arguments,
                "depends_on": self.depends_on,
            },
            ensure_ascii=False,
        )


@dataclass
class ToolCallEndEvent:
    call_id: str
    status: str  # "success" | "failure"
    result_summary: str = ""
    type: str = field(default="tool_call_end", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "call_id": self.call_id,
                "status": self.status,
                "result_summary": self.result_summary,
            },
            ensure_ascii=False,
        )


@dataclass
class HILRequestEvent:
    call_id: str
    tool_name: str
    description: str
    type: str = field(default="hil_request", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "call_id": self.call_id,
                "tool_name": self.tool_name,
                "description": self.description,
            },
            ensure_ascii=False,
        )


@dataclass
class AskUserRequestEvent:
    call_id: str
    question: str
    type: str = field(default="ask_user_request", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "call_id": self.call_id,
                "question": self.question,
            },
            ensure_ascii=False,
        )


@dataclass
class FinalAnswerEvent:
    content: str
    type: str = field(default="final_answer", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {"type": self.type, "content": self.content}, ensure_ascii=False
        )


@dataclass
class TerminatedEvent:
    reason: str
    type: str = field(default="terminated", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {"type": self.type, "reason": self.reason}, ensure_ascii=False
        )


@dataclass
class LoopWarningEvent:
    message: str
    type: str = field(default="loop_warning", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {"type": self.type, "message": self.message}, ensure_ascii=False
        )


@dataclass
class PaperIndexedEvent:
    paper_id: str
    filename: str
    type: str = field(default="paper_indexed", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "paper_id": self.paper_id,
                "filename": self.filename,
            },
            ensure_ascii=False,
        )


@dataclass
class PaperIndexFailedEvent:
    paper_id: str
    filename: str
    reason: str
    type: str = field(default="paper_index_failed", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "paper_id": self.paper_id,
                "filename": self.filename,
                "reason": self.reason,
            },
            ensure_ascii=False,
        )


@dataclass
class ErrorEvent:
    code: str
    message: str
    type: str = field(default="error", init=False)

    def to_json(self) -> str:
        return json.dumps(
            {"type": self.type, "code": self.code, "message": self.message},
            ensure_ascii=False,
        )
