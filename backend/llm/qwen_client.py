"""Qwen simple completion client for DashScope's OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from openai import APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from backend.config import QWEN_API_BASE, QWEN_MODEL

logger = logging.getLogger(__name__)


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


class QwenClient:
    def __init__(
        self,
        api_key: str,
        model: str = QWEN_MODEL,
        client: Any | None = None,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
    ):
        self.model = model
        self.client = client or AsyncOpenAI(api_key=api_key, base_url=QWEN_API_BASE)
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds

    async def complete(self, system: str, user: str, max_tokens: int = 512) -> str:
        """Run a simple text completion. Return an empty string on failure."""
        try:
            response = await self._create_completion(system, user, max_tokens)
        except Exception as exc:
            logger.warning("Qwen completion failed: %r", exc)
            return ""

        choice = _get(response, "choices", [])[0]
        message = _get(choice, "message")
        return (_get(message, "content", "") or "").strip()

    async def _create_completion(self, system: str, user: str, max_tokens: int) -> Any:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        }

        for attempt in range(self.max_retries):
            try:
                return await self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                is_last = attempt >= self.max_retries - 1
                if is_last or not _should_retry(exc):
                    raise
                delay = min(60.0, self.retry_base_seconds * (2**attempt))
                logger.warning("Qwen call failed; retrying in %.2fs: %r", delay, exc)
                if delay > 0:
                    await asyncio.sleep(delay)

        raise RuntimeError("unreachable retry state")
