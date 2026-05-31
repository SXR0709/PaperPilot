"""Shared schemas for the Part 9 eval system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExpectedChunk:
    chunk_id: str | None = None
    paper_id: str | None = None
    section: str | None = None
    weight: float = 1.0


@dataclass(frozen=True)
class RetrievalCase:
    case_id: str
    query: str
    expected: list[ExpectedChunk]
    paper_id: str | None = None
    section: str | None = None
    top_k: int = 5
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    paper_id: str
    section: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalCaseResult:
    case_id: str
    query: str
    retrieved: list[RetrievedChunk]
    expected: list[ExpectedChunk]
    metrics: dict[str, float]


@dataclass(frozen=True)
class EvalRunResult:
    suite: str
    cases: list[RetrievalCaseResult]
    summary: dict[str, float]

