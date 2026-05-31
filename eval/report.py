"""Report helpers for eval runs."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.schemas import EvalRunResult


def write_json_report(result: EvalRunResult, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def compare_summaries(
    current: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, dict[str, float]]:
    keys = sorted(set(current) | set(baseline))
    return {
        key: {
            "current": current.get(key, 0.0),
            "baseline": baseline.get(key, 0.0),
            "delta": current.get(key, 0.0) - baseline.get(key, 0.0),
        }
        for key in keys
    }


def load_summary(path: str | Path) -> dict[str, float]:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return {key: float(value) for key, value in data.get("summary", {}).items()}

