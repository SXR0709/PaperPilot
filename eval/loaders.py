"""Load eval corpus and case files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.schemas import ExpectedChunk, RetrievalCase


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_retrieval_cases(path: str | Path) -> list[RetrievalCase]:
    raw = load_json(path)
    if isinstance(raw, dict):
        raw_cases = raw.get("cases", [])
    else:
        raw_cases = raw
    return [_case_from_dict(item) for item in raw_cases]


def _case_from_dict(item: dict[str, Any]) -> RetrievalCase:
    expected = [
        ExpectedChunk(
            chunk_id=chunk.get("chunk_id"),
            paper_id=chunk.get("paper_id"),
            section=chunk.get("section"),
            weight=float(chunk.get("weight", 1.0)),
        )
        for chunk in item.get("expected", [])
    ]
    return RetrievalCase(
        case_id=item["case_id"],
        query=item["query"],
        expected=expected,
        paper_id=item.get("paper_id"),
        section=item.get("section"),
        top_k=int(item.get("top_k", 5)),
        tags=list(item.get("tags", [])),
    )

