"""Optional LLM judge adapter for L3 answer evals.

This module is intentionally dependency-light. Live judging should be wired by
passing a callable so offline tests do not hit paid APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class JudgeClient(Protocol):
    def __call__(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class JudgeResult:
    score: float
    rationale: str


def build_groundedness_prompt(question: str, answer: str, evidence: str) -> str:
    return (
        "Score whether the answer is supported by the evidence.\n"
        "Return a number from 0 to 1 followed by a short rationale.\n\n"
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Evidence:\n{evidence}\n"
    )


def parse_judge_score(text: str) -> JudgeResult:
    first_number = _first_float(text)
    score = min(max(first_number if first_number is not None else 0.0, 0.0), 1.0)
    return JudgeResult(score=score, rationale=text.strip())


def judge_groundedness(
    question: str,
    answer: str,
    evidence: str,
    client: JudgeClient,
) -> JudgeResult:
    prompt = build_groundedness_prompt(question, answer, evidence)
    return parse_judge_score(client(prompt))


def _first_float(text: str) -> float | None:
    token = ""
    for char in text:
        if char.isdigit() or char == ".":
            token += char
        elif token:
            try:
                return float(token)
            except ValueError:
                token = ""
    if token:
        try:
            return float(token)
        except ValueError:
            return None
    return None

