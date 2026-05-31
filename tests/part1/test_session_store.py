"""测试 Session 持久化。"""

import json

import pytest

from backend.harness.models import Message, ToolCall
from backend.storage.session_store import SessionStore


@pytest.fixture
def store(tmp_sessions_dir) -> SessionStore:
    return SessionStore(tmp_sessions_dir)


class TestJSONL:
    def test_append_and_load(self, store: SessionStore):
        store.create_session("s1")
        store.append_message("s1", Message(role="user", content="你好"))
        store.append_message("s1", Message(role="assistant", content="你好！"))

        msgs = store.load_messages("s1")
        assert len(msgs) == 2
        assert msgs[0].role == "user"
        assert msgs[0].content == "你好"
        assert msgs[1].role == "assistant"

    def test_append_with_tool_calls(self, store: SessionStore):
        store.create_session("s1")
        tc = ToolCall(id="c1", name="search_papers", arguments={"query": "RAG"})
        store.append_message("s1", Message(role="assistant", tool_calls=[tc]))
        store.append_message(
            "s1", Message(role="tool", content='{"result": "ok"}', tool_call_id="c1")
        )

        msgs = store.load_messages("s1")
        assert len(msgs) == 2
        assert msgs[0].tool_calls[0].name == "search_papers"
        assert msgs[1].tool_call_id == "c1"

    def test_load_nonexistent_session(self, store: SessionStore):
        msgs = store.load_messages("nonexistent")
        assert msgs == []

    def test_ts_stripped_on_load(self, store: SessionStore):
        store.create_session("s1")
        store.append_message("s1", Message(role="user", content="test"))
        msgs = store.load_messages("s1")
        # Message 对象不应包含 ts 字段
        assert not hasattr(msgs[0], "ts") or "ts" not in msgs[0].__dict__


class TestState:
    def test_save_and_load(self, store: SessionStore):
        state = {
            "reading_in_progress": {
                "paper_id": "p1",
                "current_page": 2,
                "total_pages": 8,
                "next_page": 3,
            }
        }
        store.save_state("s1", state)
        loaded = store.load_state("s1")
        assert loaded == state
        assert loaded["reading_in_progress"]["paper_id"] == "p1"

    def test_load_nonexistent_state(self, store: SessionStore):
        assert store.load_state("nonexistent") is None

    def test_delete_state(self, store: SessionStore):
        store.save_state("s1", {"key": "value"})
        store.delete_state("s1")
        assert store.load_state("s1") is None

    def test_delete_nonexistent_state(self, store: SessionStore):
        store.delete_state("nonexistent")  # 不应报错


class TestSessionIndex:
    def test_create_session(self, store: SessionStore):
        meta = store.create_session("s1", "测试会话")
        assert meta.session_id == "s1"
        assert meta.name == "测试会话"

    def test_list_sessions_sorted(self, store: SessionStore):
        store.create_session("s1", "第一个")
        import time
        time.sleep(0.05)
        store.create_session("s2", "第二个")
        # s2 的 last_updated 更晚，应排在前面
        sessions = store.list_sessions()
        assert len(sessions) == 2
        assert sessions[0].session_id == "s2"

    def test_list_sessions_empty(self, store: SessionStore):
        assert store.list_sessions() == []

    def test_update_name(self, store: SessionStore):
        store.create_session("s1", "旧名称")
        store.update_session_name("s1", "RAG 对比分析")
        sessions = store.list_sessions()
        assert sessions[0].name == "RAG 对比分析"

    def test_delete_session(self, store: SessionStore):
        store.create_session("s1")
        store.append_message("s1", Message(role="user", content="test"))
        store.save_state("s1", {"key": "value"})

        store.delete_session("s1")
        assert store.list_sessions() == []
        assert store.load_messages("s1") == []
        assert store.load_state("s1") is None

    def test_session_exists(self, store: SessionStore):
        assert not store.session_exists("s1")
        store.create_session("s1")
        assert store.session_exists("s1")

    def test_touch_updates_last_updated(self, store: SessionStore):
        import time

        store.create_session("s1")
        t1 = store.list_sessions()[0].last_updated
        time.sleep(0.05)
        store.append_message("s1", Message(role="user", content="new"))
        t2 = store.list_sessions()[0].last_updated
        assert t2 > t1

    def test_default_name(self, store: SessionStore):
        meta = store.create_session("s1")
        assert meta.name == "新会话"
