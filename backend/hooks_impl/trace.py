"""Trace persistence hooks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from backend.harness.models import Message, ToolCall, ToolFailure, ToolResult, ToolSuccess
from backend.hooks_impl.budget import count_tokens, estimate_messages_tokens
from backend.storage.trace_db import LLMCallRecord, ToolSpanRecord


@dataclass
class TraceContext:
    trace_db: object | None = None


_context = TraceContext()


def configure_trace(trace_db) -> None:
    _context.trace_db = trace_db


def reset_trace_context() -> None:
    _context.trace_db = None


def trace_start(tool_call: ToolCall, session=None, **_: object) -> None:
    if _context.trace_db is None or session is None:
        return
    _context.trace_db.insert_tool_span(
        ToolSpanRecord(
            id=None,
            session_id=session.session_id,
            call_id=tool_call.id,
            tool_name=tool_call.name,
            ts_start=_now(),
            input_tokens=count_tokens(str(tool_call.arguments)),
        )
    )


def trace_end(tool_call: ToolCall, result: ToolResult, **_: object) -> None:
    if _context.trace_db is None:
        return
    status = "success" if isinstance(result, ToolSuccess) else "failure"
    error_code = result.error_code if isinstance(result, ToolFailure) else None
    output_text = result.content if isinstance(result, ToolSuccess) else result.hint
    _context.trace_db.update_tool_span(
        call_id=tool_call.id,
        ts_end=_now(),
        status=status,
        error_code=error_code,
        output_tokens=count_tokens(output_text),
    )


def trace_recorder(
    session=None,
    messages: list[Message] | None = None,
    content: str = "",
    tool_calls: list[ToolCall] | None = None,
    step: int = 0,
    model: str | None = None,
    finish_reason: str | None = None,
    **_: object,
) -> None:
    if _context.trace_db is None or session is None:
        return
    now = _now()
    _context.trace_db.insert_llm_call(
        LLMCallRecord(
            id=None,
            session_id=session.session_id,
            step=step,
            ts_start=now,
            ts_end=now,
            model=model,
            input_tokens=estimate_messages_tokens(messages or []),
            output_tokens=count_tokens(content or ""),
            has_tool_calls=1 if tool_calls else 0,
            finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"),
        )
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
