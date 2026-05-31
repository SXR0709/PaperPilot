"""System prompt assembly tests."""

from __future__ import annotations

from backend.llm.system_prompt import (
    build_question_restatement,
    build_system_message,
    build_workspace_injection,
)
from backend.storage.bm25_index import PaperRecord


def test_system_message_contains_static_modules_and_keywords():
    message = build_system_message()

    assert message.role == "system"
    content = message.content or ""
    for keyword in [
        "## 角色",
        "## 工具使用规范",
        "## 论文阅读策略",
        "## 何时询问用户",
        "## 输出规范",
        "search_papers",
        "read_chunks",
        "read_paper",
        "ask_user",
        "depends_on",
    ]:
        assert keyword in content


def test_workspace_injection_includes_papers_and_status():
    message = build_workspace_injection(
        [
            PaperRecord(
                paper_id="p1",
                filename="Paper One.pdf",
                file_path="papers/Paper One.pdf",
                file_hash="hash1",
                size_kb=10.0,
                upload_time="2026-05-30T10:00:00",
                status="ready",
            ),
            {"paper_id": "p2", "filename": "Paper Two.pdf", "status": "processing"},
        ]
    )

    content = message.content or ""
    assert message.role == "user"
    assert "## 当前 Workspace" in content
    assert "p1: Paper One.pdf（已索引）" in content
    assert "p2: Paper Two.pdf（索引中）" in content


def test_workspace_injection_with_reading_in_progress():
    message = build_workspace_injection(
        [],
        {
            "reading_in_progress": True,
            "paper_id": "attention_is_all_you_need",
            "next_page": 3,
            "total_pages": 8,
        },
    )

    content = message.content or ""
    assert "attention_is_all_you_need" in content
    assert "当前第 2/8 页" in content
    assert 'read_paper(paper_id="attention_is_all_you_need", section="full", page=3)' in content


def test_workspace_injection_without_reading_state_has_no_reminder():
    content = build_workspace_injection([]).content or ""
    assert "未完成" not in content
    assert "暂无论文" in content


def test_question_restatement_equals_rewritten_question():
    message = build_question_restatement("对比 RAG 和 GraphRAG 的检索策略差异")

    assert message.role == "user"
    assert message.content == "对比 RAG 和 GraphRAG 的检索策略差异"
