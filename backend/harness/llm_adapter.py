"""LLM adapter for DeepSeek's OpenAI-compatible chat API."""

from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from openai import APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from backend.config import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from backend.harness.models import (
    ChatChunk,
    ChatResponse,
    Message,
    TokenUsage,
    ToolCall,
    ToolSchema,
)

logger = logging.getLogger(__name__)


class ChatModel(ABC):
    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        stream: bool = False,
    ) -> ChatResponse | AsyncIterator[ChatChunk]:
        ...


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _should_retry(exception: Exception) -> bool:
    if isinstance(exception, (RateLimitError, APITimeoutError)):
        return True
    if isinstance(exception, APIStatusError):
        return exception.status_code >= 500
    return False


class DeepSeekAdapter(ChatModel):
    def __init__(
        self,
        api_key: str,
        model: str = DEEPSEEK_MODEL,
        client: Any | None = None,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
    ):
        self.model = model
        self.client = client or AsyncOpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds

    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        stream: bool = False,
    ) -> ChatResponse | AsyncIterator[ChatChunk]:
        if stream:
            return self._stream_chat(messages, tools)
        response = await self._create_completion(messages, tools, stream=False)
        return self._response_to_chat_response(response)

    async def _create_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None,
        stream: bool,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._convert_messages(messages),
            "stream": stream,
        }
        if tools:
            kwargs["tools"] = self._convert_tools(tools)

        for attempt in range(self.max_retries):
            try:
                return await self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                is_last = attempt >= self.max_retries - 1
                if is_last or not _should_retry(exc):
                    raise
                delay = min(60.0, self.retry_base_seconds * (2**attempt))
                logger.warning("DeepSeek call failed; retrying in %.2fs: %r", delay, exc)
                if delay > 0:
                    await asyncio.sleep(delay)

        raise RuntimeError("unreachable retry state")

    def _convert_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for message in messages:
            item: dict[str, Any] = {"role": message.role}
            if message.content is not None:
                item["content"] = message.content
            elif message.role == "assistant":
                item["content"] = None

            if message.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in message.tool_calls
                ]
            if message.tool_call_id:
                item["tool_call_id"] = message.tool_call_id
            converted.append(item)
        return converted

    def _convert_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    def _response_to_chat_response(self, response: Any) -> ChatResponse:
        choice = _get(response, "choices", [])[0]
        message = _get(choice, "message")
        content = _get(message, "content")
        tool_calls = self._parse_tool_calls(_get(message, "tool_calls") or [])
        usage = _get(response, "usage")
        return ChatResponse(
            content=content,
            tool_calls=tool_calls or None,
            usage=TokenUsage(
                input_tokens=int(_get(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(_get(usage, "completion_tokens", 0) or 0),
            ),
        )

    async def _stream_chat(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None,
    ) -> AsyncIterator[ChatChunk]:
        stream = await self._create_completion(messages, tools, stream=True)
        tool_buffers: dict[int, dict[str, str]] = {}

        async for chunk in stream:
            choice = _get(chunk, "choices", [])[0]
            delta = _get(choice, "delta")

            reasoning = _get(delta, "reasoning_content")
            if reasoning:
                yield ChatChunk(reasoning_content=reasoning)

            content = _get(delta, "content")
            if content:
                yield ChatChunk(content=content)

            for raw_call in _get(delta, "tool_calls", []) or []:
                index = int(_get(raw_call, "index", 0) or 0)
                buf = tool_buffers.setdefault(
                    index, {"id": "", "name": "", "arguments": ""}
                )
                call_id = _get(raw_call, "id")
                if call_id:
                    buf["id"] = call_id
                function = _get(raw_call, "function")
                name_part = _get(function, "name")
                if name_part:
                    buf["name"] += name_part
                args_part = _get(function, "arguments")
                if args_part:
                    buf["arguments"] += args_part

            finish_reason = _get(choice, "finish_reason")
            if finish_reason in ("tool_calls", "stop"):
                for index in sorted(tool_buffers):
                    buf = tool_buffers[index]
                    yield ChatChunk(
                        tool_call=ToolCall(
                            id=buf["id"],
                            name=buf["name"],
                            arguments=json.loads(buf["arguments"] or "{}"),
                        )
                    )
                yield ChatChunk(is_done=True)

    def _parse_tool_calls(self, raw_tool_calls: list[Any]) -> list[ToolCall]:
        parsed: list[ToolCall] = []
        for raw_call in raw_tool_calls:
            function = _get(raw_call, "function")
            arguments = _get(function, "arguments", "{}") or "{}"
            parsed.append(
                ToolCall(
                    id=_get(raw_call, "id", ""),
                    name=_get(function, "name", ""),
                    arguments=json.loads(arguments),
                )
            )
        return parsed
