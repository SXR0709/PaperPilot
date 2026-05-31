"""Qwen client tests with fake OpenAI-compatible client."""

from __future__ import annotations

from types import SimpleNamespace as NS

import httpx
import pytest
from openai import APIStatusError

from backend.llm.qwen_client import QwenClient


class FakeCompletions:
    def __init__(self, effects):
        self.effects = list(effects)
        self.calls = 0
        self.kwargs = []

    async def create(self, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        effect = self.effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class FakeClient:
    def __init__(self, effects):
        self.completions = FakeCompletions(effects)
        self.chat = NS(completions=self.completions)


def _status_error(status_code: int) -> APIStatusError:
    request = httpx.Request("POST", "https://example.test/chat")
    response = httpx.Response(status_code, request=request)
    return APIStatusError("api error", response=response, body=None)


def _response(content: str):
    return NS(choices=[NS(message=NS(content=content))])


@pytest.mark.asyncio
async def test_complete_returns_text():
    client = FakeClient([_response(" rewritten question ")])
    qwen = QwenClient(api_key="test", client=client, retry_base_seconds=0)

    result = await qwen.complete("system", "user", max_tokens=128)

    assert result == "rewritten question"
    assert client.completions.kwargs[0]["max_tokens"] == 128
    assert client.completions.kwargs[0]["temperature"] == 0


@pytest.mark.asyncio
async def test_complete_retries_then_succeeds():
    client = FakeClient([_status_error(500), _response("ok")])
    qwen = QwenClient(api_key="test", client=client, retry_base_seconds=0)

    assert await qwen.complete("system", "user") == "ok"
    assert client.completions.calls == 2


@pytest.mark.asyncio
async def test_complete_returns_empty_string_on_failure():
    client = FakeClient([_status_error(400)])
    qwen = QwenClient(api_key="test", client=client, retry_base_seconds=0)

    assert await qwen.complete("system", "user") == ""
    assert client.completions.calls == 1
