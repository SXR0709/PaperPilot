"""Optional live DeepSeek smoke test."""

from __future__ import annotations

import os

import pytest

from backend.harness.llm_adapter import DeepSeekAdapter
from backend.harness.models import Message, ToolSchema


@pytest.mark.live
@pytest.mark.asyncio
async def test_deepseek_live_tool_call_smoke():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        pytest.skip("DEEPSEEK_API_KEY is not set")

    adapter = DeepSeekAdapter(api_key=api_key, retry_base_seconds=0.2)
    response = await adapter.chat(
        [Message(role="user", content="请调用 search_papers 查询 RAG。")],
        tools=[
            ToolSchema(
                name="search_papers",
                description="检索论文内容",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ],
        stream=False,
    )

    assert response.content or response.tool_calls
