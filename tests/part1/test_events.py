"""测试事件系统 to_json() 输出。"""

import json

from backend.harness.events import (
    AskUserRequestEvent,
    ErrorEvent,
    FinalAnswerEvent,
    HILRequestEvent,
    LoopWarningEvent,
    PaperIndexedEvent,
    PaperIndexFailedEvent,
    TerminatedEvent,
    ThinkingEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)


def _parse(event) -> dict:
    return json.loads(event.to_json())


class TestThinkingEvent:
    def test_basic(self):
        e = ThinkingEvent(content="正在分析...")
        d = _parse(e)
        assert d["type"] == "thinking"
        assert d["content"] == "正在分析..."


class TestToolCallStartEvent:
    def test_basic(self):
        e = ToolCallStartEvent(
            call_id="c1",
            tool_name="search_papers",
            arguments={"query": "RAG"},
            depends_on=[],
        )
        d = _parse(e)
        assert d["type"] == "tool_call_start"
        assert d["call_id"] == "c1"
        assert d["tool_name"] == "search_papers"
        assert d["depends_on"] == []

    def test_with_depends(self):
        e = ToolCallStartEvent(
            call_id="c3",
            tool_name="write_file",
            arguments={"path": "notes.md"},
            depends_on=["c1", "c2"],
        )
        d = _parse(e)
        assert d["depends_on"] == ["c1", "c2"]


class TestToolCallEndEvent:
    def test_success(self):
        e = ToolCallEndEvent(call_id="c1", status="success", result_summary="找到3个chunk")
        d = _parse(e)
        assert d["type"] == "tool_call_end"
        assert d["status"] == "success"

    def test_failure(self):
        e = ToolCallEndEvent(call_id="c2", status="failure", result_summary="PAPER_NOT_FOUND")
        d = _parse(e)
        assert d["status"] == "failure"


class TestHILRequestEvent:
    def test_basic(self):
        e = HILRequestEvent(
            call_id="c2",
            tool_name="delete_file",
            description="即将删除 paper1.pdf",
        )
        d = _parse(e)
        assert d["type"] == "hil_request"
        assert d["tool_name"] == "delete_file"


class TestAskUserRequestEvent:
    def test_basic(self):
        e = AskUserRequestEvent(call_id="c3", question="你想按主题还是时间整理？")
        d = _parse(e)
        assert d["type"] == "ask_user_request"
        assert "主题" in d["question"]


class TestFinalAnswerEvent:
    def test_basic(self):
        e = FinalAnswerEvent(content="RAG 的核心原理是...")
        d = _parse(e)
        assert d["type"] == "final_answer"
        assert "RAG" in d["content"]


class TestTerminatedEvent:
    def test_user_stop(self):
        e = TerminatedEvent(reason="用户手动停止")
        d = _parse(e)
        assert d["type"] == "terminated"
        assert d["reason"] == "用户手动停止"

    def test_max_steps(self):
        e = TerminatedEvent(reason="达到最大步数")
        d = _parse(e)
        assert d["reason"] == "达到最大步数"


class TestLoopWarningEvent:
    def test_basic(self):
        e = LoopWarningEvent(message="检测到重复操作")
        d = _parse(e)
        assert d["type"] == "loop_warning"


class TestPaperIndexedEvent:
    def test_basic(self):
        e = PaperIndexedEvent(paper_id="attention", filename="Attention.pdf")
        d = _parse(e)
        assert d["type"] == "paper_indexed"
        assert d["paper_id"] == "attention"


class TestPaperIndexFailedEvent:
    def test_basic(self):
        e = PaperIndexFailedEvent(paper_id="p1", filename="bad.pdf", reason="解析超时")
        d = _parse(e)
        assert d["type"] == "paper_index_failed"
        assert d["reason"] == "解析超时"


class TestErrorEvent:
    def test_basic(self):
        e = ErrorEvent(code="LLM_UNAVAILABLE", message="DeepSeek 暂时不可用")
        d = _parse(e)
        assert d["type"] == "error"
        assert d["code"] == "LLM_UNAVAILABLE"
