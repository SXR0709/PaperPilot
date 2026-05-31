"""Shared tool inputs and runtime dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class BaseToolInput(BaseModel):
    depends_on: list[str] = Field(
        default_factory=list,
        description="依赖的工具 call_id 列表，可并行则填 []，需要等待则填对应 id",
    )


@dataclass
class ToolContext:
    bm25_index: Any | None = None
    chroma_store: Any | None = None
    rag_pipeline: Any | None = None
    session: Any | None = None
    workspace_root: Path = Path(".")


_context = ToolContext()


def configure_tools(**kwargs: Any) -> ToolContext:
    global _context
    current = _context.__dict__.copy()
    current.update(kwargs)
    if "workspace_root" in current:
        current["workspace_root"] = Path(current["workspace_root"])
    _context = ToolContext(**current)
    return _context


def get_context() -> ToolContext:
    return _context


def reset_context() -> None:
    global _context
    _context = ToolContext()


def require_dependency(name: str) -> Any:
    value = getattr(_context, name)
    if value is None:
        raise RuntimeError(f"Tool dependency not configured: {name}")
    return value


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (_context.workspace_root / p).resolve()
