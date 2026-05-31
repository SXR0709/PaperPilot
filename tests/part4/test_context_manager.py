"""ContextManager tests."""

from __future__ import annotations

import pytest

from backend.harness.context_manager import ContextManager
from backend.harness.models import Message
from backend.harness.session import Session


class FakeQwen:
    def __init__(self):
        self.calls = []

    async def complete(self, system: str, user: str, max_tokens: int = 512) -> str:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        return "压缩摘要"


def make_session(messages: list[Message], reading=None) -> Session:
    return Session(session_id="s1", websocket=[], messages=messages, reading_in_progress=reading)


@pytest.mark.asyncio
async def test_short_history_is_not_compressed():
    qwen = FakeQwen()
    cm = ContextManager(qwen_client=qwen, history_budget=1000)
    session = make_session([Message(role="user", content="短问题")])

    assembled = await cm.assemble_context(session, "短问题")

    assert qwen.calls == []
    assert [m.role for m in assembled[:2]] == ["system", "user"]
    assert assembled[-1].content == "短问题"


@pytest.mark.asyncio
async def test_long_history_triggers_compression_once():
    qwen = FakeQwen()
    cm = ContextManager(qwen_client=qwen, history_budget=80, compression_threshold=0.5)
    messages = [Message(role="user", content=f"历史消息 {i} " + "很多内容 " * 20) for i in range(8)]
    session = make_session(messages)

    assembled1 = await cm.assemble_context(session, "当前问题")
    assembled2 = await cm.assemble_context(session, "当前问题")

    assert len(qwen.calls) == 1
    assert any((m.content or "").startswith("## 历史摘要") for m in assembled1)
    assert any((m.content or "").startswith("## 历史摘要") for m in assembled2)
    assert session.messages[0].content.startswith("## 历史摘要")
    assert len(session.messages) < len(messages)


@pytest.mark.asyncio
async def test_existing_summary_is_not_recompressed_by_itself():
    qwen = FakeQwen()
    cm = ContextManager(qwen_client=qwen, history_budget=80, compression_threshold=0.5)
    session = make_session(
        [
            Message(role="assistant", content="## 历史摘要\n" + "旧摘要 " * 40),
            Message(role="user", content="最近问题"),
        ]
    )

    await cm.assemble_context(session, "当前问题")

    assert qwen.calls == []
    assert session.messages[0].content.startswith("## 历史摘要")


@pytest.mark.asyncio
async def test_compression_keeps_old_facts_in_summary_and_recent_messages_raw():
    class FactPreservingQwen(FakeQwen):
        async def complete(self, system: str, user: str, max_tokens: int = 512) -> str:
            self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
            assert "关键事实：LADE 使用 deferred re-balancing" in user
            assert "用户偏好：用中文回答，并给出条目式总结" in user
            return (
                "关键事实：LADE 使用 deferred re-balancing。"
                "用户偏好：用中文回答，并给出条目式总结。"
            )

    qwen = FactPreservingQwen()
    cm = ContextManager(qwen_client=qwen, history_budget=180, compression_threshold=0.5)
    session = make_session(
        [
            Message(role="user", content="关键事实：LADE 使用 deferred re-balancing。" + " filler" * 30),
            Message(role="assistant", content="已记录 LADE 的关键方法。" + " filler" * 30),
            Message(role="user", content="用户偏好：用中文回答，并给出条目式总结。" + " filler" * 30),
            Message(role="assistant", content="我会按条目式中文回答。" + " filler" * 30),
            Message(role="user", content="最近问题：请对比实验设置"),
            Message(role="assistant", content="最近回答：实验设置包括 CIFAR-LT。"),
        ]
    )

    assembled = await cm.assemble_context(session, "继续沿用刚才的偏好")
    assembled_text = "\n".join(message.content or "" for message in assembled)

    assert len(qwen.calls) == 1
    assert "关键事实：LADE 使用 deferred re-balancing" in assembled_text
    assert "用户偏好：用中文回答，并给出条目式总结" in assembled_text
    assert "最近问题：请对比实验设置" in assembled_text
    assert "最近回答：实验设置包括 CIFAR-LT" in assembled_text


@pytest.mark.asyncio
async def test_workspace_injection_contains_reading_state():
    cm = ContextManager(history_budget=1000)
    session = make_session(
        [],
        reading={"paper_id": "p1", "next_page": 2, "total_pages": 4},
    )

    assembled = await cm.assemble_context(session, "继续读")

    assert "p1" in (assembled[1].content or "")
    assert "当前第 1/4 页" in (assembled[1].content or "")


def test_token_count_is_stable():
    cm = ContextManager()
    assert cm.count_tokens("hello world") == 2


@pytest.mark.asyncio
async def test_assembled_context_injects_recent_paper_context():
    cm = ContextManager(history_budget=1000)
    session = make_session([])

    assembled = await cm.assemble_context(
        session,
        "这个论文的作者是谁？",
        focused_papers=[{"paper_id": "deep_cascade", "filename": "Deep.pdf"}],
    )
    text = "\n".join(message.content or "" for message in assembled)

    assert "当前消息关注论文" in text
    assert "deep_cascade" in text
    assert "Deep.pdf" in text
