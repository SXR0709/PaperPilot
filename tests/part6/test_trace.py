from __future__ import annotations

from backend.harness.models import Message, ToolCall, ToolFailure, ToolSuccess
from backend.harness.session import Session
from backend.hooks_impl.trace import configure_trace, reset_trace_context, trace_end, trace_recorder, trace_start
from backend.storage.trace_db import TraceDB


def test_trace_start_and_end(tmp_trace_db):
    trace = TraceDB(tmp_trace_db)
    configure_trace(trace)
    session = Session(session_id="s1", websocket=[])
    call = ToolCall(id="c1", name="search_papers", arguments={"query": "RAG"})
    try:
        trace_start(call, session=session)
        trace_end(call, ToolSuccess("c1", '{"ok": true}'))

        span = trace.get_tool_span_by_call_id("c1")
        assert span is not None
        assert span.session_id == "s1"
        assert span.status == "success"
        assert span.output_tokens is not None
    finally:
        trace.close()
        reset_trace_context()


def test_trace_end_records_failure(tmp_trace_db):
    trace = TraceDB(tmp_trace_db)
    configure_trace(trace)
    session = Session(session_id="s1", websocket=[])
    call = ToolCall(id="c1", name="read_paper", arguments={})
    try:
        trace_start(call, session=session)
        trace_end(call, ToolFailure("c1", "PAPER_NOT_FOUND", "missing"))

        span = trace.get_tool_span_by_call_id("c1")
        assert span.status == "failure"
        assert span.error_code == "PAPER_NOT_FOUND"
    finally:
        trace.close()
        reset_trace_context()


def test_trace_recorder_writes_llm_call(tmp_trace_db):
    trace = TraceDB(tmp_trace_db)
    configure_trace(trace)
    session = Session(session_id="s1", websocket=[])
    try:
        trace_recorder(
            session=session,
            messages=[Message(role="user", content="hello")],
            content="answer",
            tool_calls=[],
            step=2,
            model="deepseek-v4-flash",
        )

        calls = trace.get_llm_calls_by_session("s1")
        assert len(calls) == 1
        assert calls[0].step == 2
        assert calls[0].model == "deepseek-v4-flash"
        assert calls[0].has_tool_calls == 0
    finally:
        trace.close()
        reset_trace_context()
