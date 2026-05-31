"""章节标准化映射。设计文档 §5.1。

在索引阶段完成，存入 ChromaDB metadata 已是标准名。
"""

from __future__ import annotations

import re

_SECTION_MAP: dict[str, str] = {
    "methods": "method",
    "methodology": "method",
    "proposed approach": "method",
    "proposed method": "method",
    "approach": "method",
    "model": "method",
    "framework": "method",
    "experiments": "experiment",
    "evaluation": "experiment",
    "results": "experiment",
    "experimental results": "experiment",
    "results and discussion": "experiment",
    "experimental setup": "experiment",
    "conclusions": "conclusion",
    "conclusion and future work": "conclusion",
    "discussion": "conclusion",
    "summary": "conclusion",
    "related work": "introduction",
    "related works": "introduction",
    "background": "introduction",
    "preliminaries": "introduction",
    "literature review": "introduction",
    "abstract": "abstract",
    "introduction": "introduction",
    "method": "method",
    "experiment": "experiment",
    "conclusion": "conclusion",
}


def normalize_section(raw_title: str) -> str:
    """将原始章节标题标准化。

    映射得上的返回标准名（method/experiment/conclusion/introduction/abstract），
    映射不上的保留原始标题兜底。
    """
    cleaned = re.sub(r"^[\d.]+\s*", "", raw_title).strip()
    key = cleaned.lower()
    return _SECTION_MAP.get(key, cleaned)
