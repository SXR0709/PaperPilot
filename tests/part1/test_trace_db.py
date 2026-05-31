"""测试 Trace DB。"""

import pytest

from backend.storage.trace_db import LLMCallRecord, ToolSpanRecord, TraceDB


@pytest.fixture
def trace(tmp_trace_db) -> TraceDB:
    db = TraceDB(tmp_trace_db)
    yield db
    db.close()


class TestLLMCalls:
    def test_insert_and_query(self, trace: TraceDB):
        record = LLMCallRecord(
            id=None,
            session_id="sess1",
            step=1,
            ts_start="2026-05-30T10:00:00",
            model="deepseek-v4-flash",
        )
        row_id = trace.insert_llm_call(record)
        assert row_id > 0

        calls = trace.get_llm_calls_by_session("sess1")
        assert len(calls) == 1
        assert calls[0].session_id == "sess1"
        assert calls[0].step == 1
        assert calls[0].model == "deepseek-v4-flash"

    def test_update_llm_call(self, trace: TraceDB):
        record = LLMCallRecord(
            id=None, session_id="sess1", step=1, ts_start="2026-05-30T10:00:00"
        )
        row_id = trace.insert_llm_call(record)
        trace.update_llm_call(
            row_id,
            ts_end="2026-05-30T10:00:05",
            input_tokens=1000,
            output_tokens=500,
            has_tool_calls=1,
            finish_reason="tool_calls",
        )

        calls = trace.get_llm_calls_by_session("sess1")
        c = calls[0]
        assert c.ts_end == "2026-05-30T10:00:05"
        assert c.input_tokens == 1000
        assert c.output_tokens == 500
        assert c.has_tool_calls == 1
        assert c.finish_reason == "tool_calls"

    def test_multiple_sessions(self, trace: TraceDB):
        trace.insert_llm_call(
            LLMCallRecord(None, "sess1", 1, "2026-05-30T10:00:00")
        )
        trace.insert_llm_call(
            LLMCallRecord(None, "sess2", 1, "2026-05-30T10:00:00")
        )
        assert len(trace.get_llm_calls_by_session("sess1")) == 1
        assert len(trace.get_llm_calls_by_session("sess2")) == 1

    def test_empty_session(self, trace: TraceDB):
        assert trace.get_llm_calls_by_session("nonexistent") == []


class TestToolSpans:
    def test_insert_and_query(self, trace: TraceDB):
        record = ToolSpanRecord(
            id=None,
            session_id="sess1",
            call_id="c1",
            tool_name="search_papers",
            ts_start="2026-05-30T10:00:01",
        )
        row_id = trace.insert_tool_span(record)
        assert row_id > 0

        spans = trace.get_tool_spans_by_session("sess1")
        assert len(spans) == 1
        assert spans[0].tool_name == "search_papers"

    def test_update_tool_span(self, trace: TraceDB):
        record = ToolSpanRecord(
            id=None,
            session_id="sess1",
            call_id="c1",
            tool_name="search_papers",
            ts_start="2026-05-30T10:00:01",
        )
        trace.insert_tool_span(record)
        trace.update_tool_span(
            call_id="c1",
            ts_end="2026-05-30T10:00:02",
            status="success",
            output_tokens=200,
        )

        span = trace.get_tool_span_by_call_id("c1")
        assert span is not None
        assert span.status == "success"
        assert span.ts_end == "2026-05-30T10:00:02"
        assert span.output_tokens == 200

    def test_get_by_call_id_not_found(self, trace: TraceDB):
        assert trace.get_tool_span_by_call_id("nonexistent") is None

    def test_failure_span(self, trace: TraceDB):
        record = ToolSpanRecord(
            id=None,
            session_id="sess1",
            call_id="c2",
            tool_name="delete_file",
            ts_start="2026-05-30T10:00:03",
        )
        trace.insert_tool_span(record)
        trace.update_tool_span(
            call_id="c2",
            ts_end="2026-05-30T10:00:04",
            status="failure",
            error_code="FILE_NOT_FOUND",
        )

        span = trace.get_tool_span_by_call_id("c2")
        assert span.status == "failure"
        assert span.error_code == "FILE_NOT_FOUND"
