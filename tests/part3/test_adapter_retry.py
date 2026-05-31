"""DeepSeek adapter retry behavior."""

from __future__ import annotations

from types import SimpleNamespace as NS

import httpx
import pytest
from openai import APIStatusError

from backend.harness.llm_adapter import DeepSeekAdapter
from backend.harness.models import Message


class FakeCompletions:
    def __init__(self, effects):
        self.effects = list(effects)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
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


def _ok_response():
    return NS(
        choices=[NS(message=NS(content="ok", tool_calls=None))],
        usage=NS(prompt_tokens=1, completion_tokens=1),
    )


@pytest.mark.asyncio
async def test_retries_5xx_then_succeeds():
    client = FakeClient([_status_error(500), _ok_response()])
    adapter = DeepSeekAdapter(
        api_key="test", client=client, retry_base_seconds=0, max_retries=3
    )

    result = await adapter.chat([Message(role="user", content="hello")])

    assert result.content == "ok"
    assert client.completions.calls == 2


@pytest.mark.asyncio
async def test_4xx_does_not_retry():
    client = FakeClient([_status_error(400)])
    adapter = DeepSeekAdapter(
        api_key="test", client=client, retry_base_seconds=0, max_retries=3
    )

    with pytest.raises(APIStatusError):
        await adapter.chat([Message(role="user", content="hello")])

    assert client.completions.calls == 1


@pytest.mark.asyncio
async def test_exhausts_retry_budget():
    client = FakeClient([_status_error(500), _status_error(502), _status_error(503)])
    adapter = DeepSeekAdapter(
        api_key="test", client=client, retry_base_seconds=0, max_retries=3
    )

    with pytest.raises(APIStatusError):
        await adapter.chat([Message(role="user", content="hello")])

    assert client.completions.calls == 3
