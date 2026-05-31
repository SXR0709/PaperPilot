"""Query rewriter tests."""

from __future__ import annotations

import pytest

from backend.harness.models import Message
from backend.llm.query_rewriter import rewrite_query


class FakeQwen:
    def __init__(self, result: str):
        self.result = result
        self.calls = []

    async def complete(self, system: str, user: str, max_tokens: int = 512) -> str:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        return self.result


@pytest.mark.asyncio
async def test_rewrites_reference_with_paper_context():
    qwen = FakeQwen("总结 attention_is_all_you_need 论文的 method 章节。")

    result = await rewrite_query(
        "上面那篇论文的方法是什么？",
        history=[Message(role="assistant", content="刚才讨论的是 Attention is All You Need。")],
        papers=[
            {
                "paper_id": "attention_is_all_you_need",
                "filename": "Attention is All You Need.pdf",
                "status": "ready",
            }
        ],
        qwen_client=qwen,
    )

    assert result == "总结 attention_is_all_you_need 论文的 method 章节。"
    assert "Attention is All You Need.pdf" in qwen.calls[0]["user"]
    assert "上面那篇论文的方法是什么？" in qwen.calls[0]["user"]


@pytest.mark.asyncio
async def test_keeps_multi_intent_rewrite():
    qwen = FakeQwen("1. 检索 RAG 的方法。\n2. 检索 GraphRAG 的方法。\n3. 对比两者差异。")

    result = await rewrite_query("比较 RAG 和 GraphRAG", [], [], qwen)

    assert "1." in result
    assert "GraphRAG" in result


@pytest.mark.asyncio
async def test_falls_back_to_original_when_qwen_returns_empty():
    qwen = FakeQwen("")

    result = await rewrite_query("原始问题", [], [], qwen)

    assert result == "原始问题"


@pytest.mark.asyncio
async def test_preserves_explicit_paper_id_from_at_mention():
    qwen = FakeQwen("讲解这篇论文的作者信息")

    result = await rewrite_query(
        "关于论文《Deep.pdf》（paper_id: deep_cascade），讲解这篇论文的作者信息",
        history=[],
        papers=[
            {
                "paper_id": "deep_cascade",
                "filename": "Deep.pdf",
                "status": "ready",
            }
        ],
        qwen_client=qwen,
    )

    assert "deep_cascade" in result
    assert "讲解这篇论文的作者信息" in result


@pytest.mark.asyncio
async def test_preserves_focus_paper_id_from_metadata():
    qwen = FakeQwen("讲解这篇论文的作者信息")

    result = await rewrite_query(
        "讲解这篇论文的作者信息",
        history=[],
        papers=[],
        qwen_client=qwen,
        focus_papers=[{"paper_id": "deep_cascade", "filename": "Deep.pdf"}],
    )

    assert "deep_cascade" in result
    assert "Deep.pdf" in qwen.calls[0]["user"]
