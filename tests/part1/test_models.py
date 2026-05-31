"""测试核心数据模型 序列化/反序列化。"""

import json

from backend.harness.models import (
    ChatResponse,
    Message,
    ToolCall,
    ToolFailure,
    ToolSchema,
    ToolSuccess,
    TokenUsage,
)


class TestToolCall:
    def test_to_dict(self):
        tc = ToolCall(id="c1", name="search_papers", arguments={"query": "RAG"})
        d = tc.to_dict()
        assert d == {"id": "c1", "name": "search_papers", "arguments": {"query": "RAG"}}

    def test_from_dict(self):
        d = {"id": "c2", "name": "read_paper", "arguments": {"paper_id": "p1"}}
        tc = ToolCall.from_dict(d)
        assert tc.id == "c2"
        assert tc.name == "read_paper"
        assert tc.arguments == {"paper_id": "p1"}

    def test_roundtrip(self):
        tc = ToolCall(id="c3", name="delete_file", arguments={"path": "./a.pdf"})
        assert ToolCall.from_dict(tc.to_dict()) == tc


class TestMessage:
    def test_user_message(self):
        msg = Message(role="user", content="你好")
        d = msg.to_dict()
        assert d == {"role": "user", "content": "你好"}
        assert "tool_calls" not in d
        assert "tool_call_id" not in d

    def test_assistant_with_tool_calls(self):
        tc = ToolCall(id="c1", name="search_papers", arguments={"query": "RAG"})
        msg = Message(role="assistant", tool_calls=[tc])
        d = msg.to_dict()
        assert d["role"] == "assistant"
        assert "content" not in d
        assert len(d["tool_calls"]) == 1
        assert d["tool_calls"][0]["name"] == "search_papers"

    def test_tool_result_message(self):
        msg = Message(role="tool", content='{"result": "ok"}', tool_call_id="c1")
        d = msg.to_dict()
        assert d["role"] == "tool"
        assert d["tool_call_id"] == "c1"
        assert d["content"] == '{"result": "ok"}'

    def test_from_dict_full(self):
        d = {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "name": "list_papers", "arguments": {}},
                {"id": "c2", "name": "search_papers", "arguments": {"query": "RAG"}},
            ],
        }
        msg = Message.from_dict(d)
        assert msg.role == "assistant"
        assert msg.content is None
        assert len(msg.tool_calls) == 2
        assert msg.tool_calls[1].name == "search_papers"

    def test_json_roundtrip(self):
        msg = Message(role="user", content="对比 RAG 和 GraphRAG")
        restored = Message.from_json(msg.to_json())
        assert restored.role == msg.role
        assert restored.content == msg.content

    def test_json_roundtrip_with_tool_calls(self):
        tc = ToolCall(id="c1", name="search_papers", arguments={"query": "RAG", "depends_on": []})
        msg = Message(role="assistant", tool_calls=[tc])
        restored = Message.from_json(msg.to_json())
        assert restored.tool_calls[0].arguments["query"] == "RAG"

    def test_from_dict_missing_optional_fields(self):
        d = {"role": "user", "content": "hello"}
        msg = Message.from_dict(d)
        assert msg.tool_calls is None
        assert msg.tool_call_id is None


class TestToolSchema:
    def test_to_dict(self):
        ts = ToolSchema(
            name="search_papers",
            description="检索论文",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        )
        d = ts.to_dict()
        assert d["name"] == "search_papers"
        assert "properties" in d["parameters"]


class TestTokenUsage:
    def test_total(self):
        u = TokenUsage(input_tokens=100, output_tokens=50)
        assert u.total_tokens == 150

    def test_default_zero(self):
        u = TokenUsage()
        assert u.total_tokens == 0


class TestToolResult:
    def test_success_to_message(self):
        s = ToolSuccess(tool_call_id="c1", content='{"chunks": []}')
        msg = s.to_message()
        assert msg.role == "tool"
        assert msg.tool_call_id == "c1"
        assert msg.content == '{"chunks": []}'

    def test_failure_to_message(self):
        f = ToolFailure(
            tool_call_id="c2",
            error_code="PAPER_NOT_FOUND",
            hint="请先调用 list_papers",
        )
        msg = f.to_message()
        assert msg.role == "tool"
        payload = json.loads(msg.content)
        assert payload["error"] == "PAPER_NOT_FOUND"
        assert "list_papers" in payload["hint"]
