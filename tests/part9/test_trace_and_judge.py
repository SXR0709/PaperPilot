from __future__ import annotations

from eval.graders.llm_judge import parse_judge_score
from eval.graders.trace_checker import contains_ordered_subsequence, tool_order


def test_trace_tool_order_and_subsequence():
    events = [
        {"tool_name": "search_papers"},
        {"tool_name": "read_chunks"},
        {"type": "message"},
    ]

    assert tool_order(events) == ["search_papers", "read_chunks"]
    assert contains_ordered_subsequence(tool_order(events), ["search_papers", "read_chunks"])


def test_parse_judge_score_clamps_score():
    result = parse_judge_score("1.2 The answer is fully grounded.")

    assert result.score == 1.0
    assert "grounded" in result.rationale

