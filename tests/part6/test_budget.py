from __future__ import annotations

import pytest

from backend.harness.hooks import HookTerminateError
from backend.harness.models import Message
from backend.hooks_impl.budget import token_budget_check


def test_token_under_budget_passes():
    token_budget_check([Message(role="user", content="hello")], max_tokens=100)


def test_token_over_budget_raises():
    with pytest.raises(HookTerminateError):
        token_budget_check([Message(role="user", content="hello " * 100)], max_tokens=10)
