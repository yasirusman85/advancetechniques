"""
tests/conftest.py — Shared pytest fixtures
"""

import pytest
from tank.types import Message, ToolCall, ToolResult


@pytest.fixture
def sample_messages():
    return [
        Message.system("You are a helpful assistant."),
        Message.user("What is 2 + 2?"),
        Message.assistant("4"),
        Message.user("And 4 + 4?"),
    ]


@pytest.fixture
def sample_tool_call():
    return ToolCall(id="call_test_1", name="add", arguments={"a": 3, "b": 4})


@pytest.fixture
def sample_tool_result():
    return ToolResult(tool_call_id="call_test_1", name="add", result=7)
