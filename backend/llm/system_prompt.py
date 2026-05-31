"""System prompt assembly for the paper analysis agent."""

from __future__ import annotations

from typing import Any

from backend.harness.models import Message


M1_ROLE = """## 角色
你是一个本地论文库的智能分析助手。
用户会上传 PDF 论文，你帮他们阅读、分析、对比、整理。

你的工作方式：
- 通过工具读取论文内容，不凭空推断论文说了什么
- 每一步推理都基于工具返回的实际内容
- 不确定时主动问用户，不猜测用户意图
"""

M2_TOOL_USAGE = """## 工具使用规范
检索 vs 精读：
- 不知道答案在哪 -> search_papers 语义检索（返回候选预览，不含完整原文）
- search_papers 后，通过 preview 判断值得展开的 chunk -> read_chunks 取完整原文
- 已知论文、已知章节、需要按顺序完整读取 -> read_paper

文件操作：
- 多步操作先规划完整方案，一次性提交，不要一步一步问用户确认

信息来源：
- 论文内容必须来自工具返回，不凭印象推断论文说了什么
"""

M3_READING = """## 论文阅读策略
采用渐进式阅读，按需获取信息，不一次性加载全文：

1. 先用 search_papers 找到相关论文和片段（返回候选清单，每条含 preview 预览摘要，不是完整原文）
2. 看 preview 和 score 判断哪些 chunk 值得展开 -> read_chunks(chunk_ids=[...]) 取完整原文
3. 需要深入了解某篇，先读 abstract 确认相关性（read_paper + section="abstract"）
4. abstract 确认相关后，再按需读具体章节：
   - 了解技术方案 -> method
   - 对比实验结果 -> experiment
   - 快速了解结论 -> conclusion
5. 只有明确需要全文时才用 section="full"

不要一开始就读 full，不要同时加载多篇论文的完整内容。
"""

M4_ASK_USER = """## 何时询问用户
只在以下情况才调用 ask_user：
- 用户意图有多种理解，且不同理解会导致完全不同的行动
- 缺少关键信息，没有它无法继续推进任务

不要在这些情况下问：
- 能从工具结果推断的信息（先试，失败了再问）
- 无关紧要的细节（做出合理假设，继续推进）
- 已经在对话历史里出现过的信息

问的时候要具体：
差：你想怎么整理论文？
好：你想按主题分文件夹，还是按时间分？
"""

M5_OUTPUT = """## 输出规范
用中文回答用户问题。
引用论文内容时注明来源：（来自 [paper_id]，[章节名] 章节）
不要编造工具没有返回的内容。

调用多个工具时，在每个工具的 arguments 里声明 depends_on：

可并行（无依赖）：
[
  {"name": "search_papers", "arguments": {"query": "RAG", "depends_on": []}},
  {"name": "search_papers", "arguments": {"query": "GraphRAG", "depends_on": []}}
]

需要等待某个工具完成后再执行：
[
  {"name": "search_papers", "arguments": {"query": "RAG", "depends_on": []}},
  {"name": "write_file", "arguments": {"path": "notes.md", "content": "...", "depends_on": ["c1"]}}
]
"""

M6_SPECIFIED_PAPERS = """## 用户指定论文
如果用户消息中出现“用户当前指定论文”或“用户本轮指定论文”，必须优先围绕这些 paper_id 回答。
如果用户问题本身已经包含 paper_id，也必须优先围绕该 paper_id 回答，并在后续指代“这篇论文/它/该论文”时沿用最近明确出现的 paper_id。
如果上下文中出现“最近明确指定论文”，它只用于指代消解；当用户问“这篇论文/它/该论文”时，优先理解为该 paper_id。
需要检索时，在 search_papers 参数中填写对应 paper_id；需要精读时，直接用 read_paper 的对应 paper_id。
除非用户明确要求对比全库，否则不要把未指定论文混入答案。"""


M6_SPECIFIED_PAPERS = """## 用户指定论文
如果上下文中出现“当前消息关注论文”，它只表示用户本轮通过 @ 指定的论文，不是长期会话状态。
如果改写后的用户问题包含 paper_id，必须围绕该 paper_id 回答。
需要检索时，在 search_papers 参数中填写对应 paper_id；需要精读时，直接用 read_paper 的对应 paper_id。
如果用户当前问题明确出现新的论文名、方法名、文件名片段或 paper_id，优先使用当前问题中的实体。"""


def build_system_message() -> Message:
    content = "\n\n---\n\n".join(
        [M1_ROLE, M2_TOOL_USAGE, M3_READING, M4_ASK_USER, M5_OUTPUT, M6_SPECIFIED_PAPERS]
    )
    return Message(role="system", content=content)


def build_workspace_injection(
    papers: list[Any], reading_in_progress: dict | None = None
) -> Message:
    lines = ["## 当前 Workspace", ""]
    if papers:
        lines.extend(_format_paper(paper) for paper in papers)
    else:
        lines.append("- 暂无论文")

    if reading_in_progress:
        lines.extend(["", _format_reading_reminder(reading_in_progress)])

    return Message(role="user", content="\n".join(lines))


def build_question_restatement(rewritten_question: str) -> Message:
    return Message(role="user", content=rewritten_question)


def _format_paper(paper: Any) -> str:
    paper_id = _get_field(paper, "paper_id", "")
    filename = _get_field(paper, "filename", paper_id)
    status = _get_field(paper, "status", "")
    indexed = _get_field(paper, "indexed", None)
    status_text = _status_text(status, indexed)
    return f"- {paper_id}: {filename}（{status_text}）"


def _status_text(status: str, indexed: bool | None) -> str:
    if indexed is True or status == "ready":
        return "已索引"
    if status == "processing":
        return "索引中"
    if status == "failed":
        return "索引失败"
    return "未索引"


def _format_reading_reminder(state: dict) -> str:
    paper_id = state.get("paper_id", "")
    next_page = int(state.get("next_page", 1))
    total_pages = int(state.get("total_pages", next_page))
    current_page = max(1, next_page - 1)
    remaining = max(0, total_pages - current_page)
    return (
        f"[未完成] {paper_id} 全文还有 {remaining} 页未读"
        f"（当前第 {current_page}/{total_pages} 页）\n"
        f"请继续调用 read_paper(paper_id=\"{paper_id}\", section=\"full\", page={next_page})"
    )


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)
