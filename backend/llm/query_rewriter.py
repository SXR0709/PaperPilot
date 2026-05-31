"""Question rewriting with Qwen and safe fallback."""

from __future__ import annotations

import re
from typing import Any

from backend.config import REWRITE_HISTORY_TURNS
from backend.harness.models import Message
from backend.llm.qwen_client import QwenClient


REWRITE_SYSTEM_PROMPT = """你是论文分析 Agent 的问题改写器。你的任务是把用户当前问题改写成明确、可检索、可执行的问题。
要求：
- 解析指代词，例如“上面那篇论文”“它的方法”“这篇论文”
- 当前消息关注论文只用于理解本轮通过 @ 指定的论文；如果存在，改写结果必须保留对应 paper_id
- 如果用户当前问题明确出现新的论文名、方法名、文件名片段或 paper_id，优先使用当前问题中的实体
- 保留用户原本语言，默认用中文输出
- 如果用户有多个意图，拆成清晰的多项任务
- 不要回答问题，只输出改写后的问题
- 信息不足时不要编造，保留必要的不确定性"""


async def rewrite_query(
    question: str,
    history: list[Message],
    papers: list[Any],
    qwen_client: QwenClient,
    history_turns: int = REWRITE_HISTORY_TURNS,
    focus_papers: list[dict[str, str]] | None = None,
) -> str:
    """Rewrite a user question; fall back to the original question on failure."""
    stripped = question.strip()
    if not stripped:
        return question

    focus_papers = focus_papers or []
    user_prompt = _build_rewrite_prompt(
        stripped,
        history,
        papers,
        history_turns,
        focus_papers,
    )
    rewritten = await qwen_client.complete(
        system=REWRITE_SYSTEM_PROMPT,
        user=user_prompt,
        max_tokens=512,
    )
    rewritten = rewritten.strip()
    if not rewritten:
        return question
    return _preserve_explicit_paper_refs(stripped, rewritten, focus_papers)


def _build_rewrite_prompt(
    question: str,
    history: list[Message],
    papers: list[Any],
    history_turns: int = REWRITE_HISTORY_TURNS,
    focus_papers: list[dict[str, str]] | None = None,
) -> str:
    recent_messages = history[-history_turns * 2 :]
    history_text = "\n".join(_format_message(m) for m in recent_messages) or "无"
    papers_text = "\n".join(_format_paper(p) for p in papers) or "无"
    focus_text = "\n".join(_format_paper(p) for p in (focus_papers or [])) or "无"

    return (
        "## 当前论文列表\n"
        f"{papers_text}\n\n"
        "## 当前消息关注论文\n"
        f"{focus_text}\n\n"
        "## 最近对话\n"
        f"{history_text}\n\n"
        "## 用户当前问题\n"
        f"{question}\n\n"
        "请只输出改写后的明确问题。"
    )


def _format_message(message: Message) -> str:
    if message.tool_calls:
        calls = ", ".join(call.name for call in message.tool_calls)
        content = f"[tool_calls: {calls}]"
    else:
        content = message.content or ""
    return f"{message.role}: {content}"


def _format_paper(paper: Any) -> str:
    paper_id = _get_field(paper, "paper_id", "")
    filename = _get_field(paper, "filename", "")
    status = _get_field(paper, "status", "")
    return f"- {paper_id}: {filename} ({status})"


def _preserve_explicit_paper_refs(
    question: str,
    rewritten: str,
    focus_papers: list[dict[str, str]] | None = None,
) -> str:
    paper_ids = list(dict.fromkeys(re.findall(r"paper_id:\s*([A-Za-z0-9_.-]+)", question)))
    for paper in focus_papers or []:
        paper_id = str(paper.get("paper_id") or "").strip()
        if paper_id and paper_id not in paper_ids:
            paper_ids.append(paper_id)
    missing = [paper_id for paper_id in paper_ids if paper_id not in rewritten]
    if not missing:
        return rewritten
    refs = "、".join(f"paper_id: {paper_id}" for paper_id in missing)
    return f"关于论文（{refs}），{rewritten}"


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)
