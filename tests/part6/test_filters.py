from __future__ import annotations

from backend.harness.models import Message, ToolCall, ToolFailure, ToolSuccess
from backend.harness.session import Session
from backend.hooks_impl.filters import filter_sensitive_text, result_filter, sensitive_filter, token_stats


def test_filter_sensitive_text_api_key_and_password():
    text = "key sk-abcdefgh123456 password=supersecret"

    filtered = filter_sensitive_text(text)

    assert "sk-abcdefgh" not in filtered
    assert "supersecret" not in filtered
    assert "[FILTERED]" in filtered


def test_sensitive_filter_mutates_messages_and_tool_args():
    messages = [
        Message(role="user", content="api_key=abc123456"),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="c1", name="write_file", arguments={"content": "sk-secretsecret"})
            ],
        ),
    ]

    sensitive_filter(messages)

    assert "abc123456" not in messages[0].content
    assert messages[1].tool_calls[0].arguments["content"] == "[FILTERED]"


def test_result_filter_success_and_failure():
    success = ToolSuccess("c1", "token sk-abcdefgh123456")
    failure = ToolFailure("c2", "ERR", "password: badsecret")

    result_filter(success)
    result_filter(failure)

    assert "sk-" not in success.content
    assert "badsecret" not in failure.hint


def test_no_sensitive_content_is_unchanged():
    assert filter_sensitive_text("normal content") == "normal content"


def test_token_stats_accumulates_on_session():
    session = Session(session_id="s1", websocket=[])

    token_stats(session=session, content="hello world")
    token_stats(session=session, result=ToolSuccess("c1", "tool output"))

    assert session.token_stats["llm_output_tokens"] > 0
    assert session.token_stats["tool_output_tokens"] > 0
