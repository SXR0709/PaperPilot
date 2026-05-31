"""Tool registration and execution runtime."""

from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from backend.harness.hooks import HookRegistry, default_hooks
from backend.harness.models import (
    ToolCall,
    ToolFailure,
    ToolResult,
    ToolSchema,
    ToolSuccess,
)

logger = logging.getLogger(__name__)


class ToolError(Exception):
    def __init__(self, error_code: str, hint: str):
        super().__init__(hint)
        self.error_code = error_code
        self.hint = hint


@dataclass
class ToolEntry:
    fn: Callable[..., Any]
    input_model: type[BaseModel]
    schema: ToolSchema


_registry: dict[str, ToolEntry] = {}


def clear_registry() -> None:
    _registry.clear()


def register(
    fn: Callable[..., Any],
    input_model: type[BaseModel],
    description: str,
    name: str | None = None,
) -> None:
    tool_name = name or fn.__name__
    _registry[tool_name] = ToolEntry(
        fn=fn,
        input_model=input_model,
        schema=ToolSchema(
            name=tool_name,
            description=description,
            parameters=input_model.model_json_schema(),
        ),
    )


def get_all_schemas() -> list[ToolSchema]:
    return [entry.schema for entry in _registry.values()]


async def execute(
    tool_call: ToolCall,
    hooks: HookRegistry | None = None,
    **hook_kwargs: Any,
) -> ToolResult:
    hook_registry = hooks or default_hooks
    await hook_registry.run("pre_tool_call", tool_call=tool_call, **hook_kwargs)

    entry = _registry.get(tool_call.name)
    if entry is None:
        result: ToolResult = ToolFailure(
            tool_call_id=tool_call.id,
            error_code="TOOL_NOT_FOUND",
            hint=f"工具 {tool_call.name} 不存在",
        )
        await hook_registry.run(
            "post_tool_call", tool_call=tool_call, result=result, **hook_kwargs
        )
        return result

    try:
        validated = entry.input_model(**tool_call.arguments)
    except ValidationError as exc:
        result = ToolFailure(
            tool_call_id=tool_call.id,
            error_code="INVALID_ARGUMENTS",
            hint=_format_validation_error(exc),
        )
        await hook_registry.run(
            "post_tool_call", tool_call=tool_call, result=result, **hook_kwargs
        )
        return result

    kwargs = validated.model_dump(exclude={"depends_on"})
    try:
        raw = entry.fn(**kwargs)
        if inspect.isawaitable(raw):
            raw = await raw
        result = ToolSuccess(tool_call_id=tool_call.id, content=_serialize_tool_output(raw))
    except ToolError as exc:
        result = ToolFailure(
            tool_call_id=tool_call.id,
            error_code=exc.error_code,
            hint=exc.hint,
        )
    except Exception as exc:
        logger.exception("Tool %s failed unexpectedly", tool_call.name)
        result = ToolFailure(
            tool_call_id=tool_call.id,
            error_code="INTERNAL_ERROR",
            hint=f"工具执行异常：{exc}",
        )

    await hook_registry.run("post_tool_call", tool_call=tool_call, result=result, **hook_kwargs)
    return result


def _serialize_tool_output(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    return json.dumps(raw, ensure_ascii=False)


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        loc = ".".join(str(p) for p in error.get("loc", [])) or "arguments"
        parts.append(f"{loc}: {error.get('msg', '参数无效')}")
    return "; ".join(parts)
