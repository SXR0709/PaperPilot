"""MemoryState integration tests."""

from __future__ import annotations

import pytest

from backend.harness.memory_state import MemoryState
from backend.harness.models import Message
from backend.storage.session_store import SessionStore


class FakeQwen:
    async def complete(self, system: str, user: str, max_tokens: int = 512) -> str:
        return "RAG 对比"


def test_append_and_load_messages(tmp_sessions_dir):
    memory = MemoryState(SessionStore(tmp_sessions_dir))

    memory.append_message("s1", Message(role="user", content="hello"))

    assert memory.load_messages("s1") == [Message(role="user", content="hello")]


def test_reading_state_lifecycle(tmp_sessions_dir):
    memory = MemoryState(SessionStore(tmp_sessions_dir))

    memory.set_reading_in_progress("s1", {"paper_id": "p1", "next_page": 2})
    assert memory.load_state("s1") == {
        "reading_in_progress": {"paper_id": "p1", "next_page": 2}
    }

    memory.clear_reading_in_progress("s1")
    assert memory.load_state("s1") is None


@pytest.mark.asyncio
async def test_auto_name_session_updates_index(tmp_sessions_dir):
    store = SessionStore(tmp_sessions_dir)
    memory = MemoryState(store, qwen_client=FakeQwen())

    name = await memory.auto_name_session("s1", [Message(role="user", content="比较 RAG")])

    assert name == "RAG 对比"
    assert store.list_sessions()[0].name == "RAG 对比"
