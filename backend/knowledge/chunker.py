"""Hybrid 切块策略。设计文档 §5.1。

1. 按 ## / ### header 边界切成语义块
2. 超 800 token 的块滑动窗口二次切（overlap 100）
3. 低于 50 token 的块合并到上一块
4. 加 header 前缀
5. 生成确定性 chunk_id
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import tiktoken

from backend.config import CHUNK_MAX_TOKENS, CHUNK_MIN_TOKENS, CHUNK_OVERLAP_TOKENS
from backend.knowledge.section_normalizer import normalize_section

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    section: str
    chunk_index: int
    text: str
    page: int


@dataclass
class _RawSection:
    """解析 markdown 后的原始章节。"""
    title: str
    level: int  # header 层级 (2 for ##, 3 for ###)
    content: str


def chunk_document(
    markdown: str,
    paper_id: str,
    paper_title: str = "",
) -> list[Chunk]:
    """将 Markdown 文档切块。

    Args:
        markdown: Marker 解析后的 Markdown 文本
        paper_id: 论文 ID
        paper_title: 论文标题（用于 header 前缀）

    Returns:
        切块结果列表，chunk_id 确定性生成
    """
    sections = _parse_sections(markdown)
    if not sections:
        sections = [_RawSection(title="full", level=2, content=markdown)]

    raw_chunks: list[tuple[str, str]] = []  # (section_name, text_with_prefix)

    for sec in sections:
        section_name = normalize_section(sec.title)
        prefix = _build_prefix(paper_title, sec.title)
        text = f"{prefix}\n{sec.content}" if sec.content.strip() else ""
        if not text.strip():
            continue

        token_count = count_tokens(text)

        if token_count <= CHUNK_MAX_TOKENS:
            raw_chunks.append((section_name, text))
        else:
            sub_chunks = _split_long_text(sec.content, CHUNK_MAX_TOKENS, CHUNK_OVERLAP_TOKENS, prefix)
            for sc in sub_chunks:
                raw_chunks.append((section_name, sc))

    merged = _merge_short_chunks(raw_chunks, CHUNK_MIN_TOKENS)

    chunks: list[Chunk] = []
    section_counters: dict[str, int] = {}
    global_index = 0

    for section_name, text in merged:
        idx = section_counters.get(section_name, 0)
        section_counters[section_name] = idx + 1
        chunk_id = f"{paper_id}__{section_name}__{idx}"
        chunks.append(Chunk(
            chunk_id=chunk_id,
            paper_id=paper_id,
            section=section_name,
            chunk_index=global_index,
            text=text,
            page=1,
        ))
        global_index += 1

    return chunks


def _parse_sections(markdown: str) -> list[_RawSection]:
    """解析 Markdown，按 ## 和 ### header 切分。"""
    header_pattern = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)
    matches = list(header_pattern.finditer(markdown))

    if not matches:
        return []

    sections: list[_RawSection] = []

    # 如果第一个 header 前有内容，归为 preamble
    if matches[0].start() > 0:
        preamble = markdown[: matches[0].start()].strip()
        if preamble:
            sections.append(_RawSection(title="abstract", level=2, content=preamble))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        content = markdown[start:end].strip()
        sections.append(_RawSection(title=title, level=level, content=content))

    return sections


def _build_prefix(paper_title: str, section_title: str) -> str:
    """构建 header 前缀：[论文名 > 章节名]"""
    if paper_title:
        return f"[{paper_title} > {section_title}]"
    return f"[{section_title}]"


def _split_long_text(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    prefix: str,
) -> list[str]:
    """滑动窗口切分过长文本。"""
    tokens = _enc.encode(text)
    prefix_tokens = count_tokens(prefix + "\n")
    effective_max = max_tokens - prefix_tokens
    if effective_max <= overlap_tokens:
        effective_max = max_tokens // 2

    stride = effective_max - overlap_tokens
    if stride <= 0:
        stride = effective_max

    result: list[str] = []
    pos = 0
    while pos < len(tokens):
        end = min(pos + effective_max, len(tokens))
        chunk_text = _enc.decode(tokens[pos:end])
        result.append(f"{prefix}\n{chunk_text}")
        if end >= len(tokens):
            break
        pos += stride

    return result


def _merge_short_chunks(
    chunks: list[tuple[str, str]],
    min_tokens: int,
) -> list[tuple[str, str]]:
    """将过短的块合并到上一块。"""
    if not chunks:
        return []

    merged: list[tuple[str, str]] = [chunks[0]]

    for section_name, text in chunks[1:]:
        if count_tokens(text) < min_tokens and merged:
            prev_section, prev_text = merged[-1]
            merged[-1] = (prev_section, prev_text + "\n\n" + text)
        else:
            merged.append((section_name, text))

    return merged
