"""
tests/unit/test_types.py — Core types tests
"""

import pytest
from tank.types import (
    Message, Role, ToolCall, ToolResult, ToolSchema,
    LLMResponse, StreamChunk, ChunkType, Usage, Document, AgentResult
)


class TestMessage:
    def test_system_factory(self):
        msg = Message.system("You are a bot")
        assert msg.role == Role.SYSTEM
        assert msg.content == "You are a bot"

    def test_user_factory(self):
        msg = Message.user("Hello")
        assert msg.role == Role.USER

    def test_assistant_factory(self):
        msg = Message.assistant("Hi there", tool_calls=None)
        assert msg.role == Role.ASSISTANT
        assert msg.content == "Hi there"

    def test_tool_message(self):
        result = ToolResult(tool_call_id="call_123", name="search", result="Found it")
        msg = Message.tool(result)
        assert msg.role == Role.TOOL
        assert msg.tool_result == result


class TestToolCall:
    def test_auto_id(self):
        tc = ToolCall(name="my_tool", arguments={"x": 1})
        assert tc.id.startswith("call_")

    def test_explicit_id(self):
        tc = ToolCall(id="custom_id", name="my_tool", arguments={})
        assert tc.id == "custom_id"


class TestToolSchema:
    def test_basic_schema(self):
        schema = ToolSchema(
            name="add",
            description="Adds two numbers",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        )
        assert schema.name == "add"
        assert "properties" in schema.parameters


class TestUsage:
    def test_from_counts(self):
        usage = Usage.from_counts(100, 50)
        assert usage.input_tokens == 100
        assert usage.output_tokens == 50
        assert usage.total_tokens == 150


class TestDocument:
    def test_auto_id(self):
        doc = Document(text="hello")
        assert len(doc.id) == 32  # uuid hex

    def test_with_metadata(self):
        doc = Document(text="content", metadata={"source": "wiki"})
        assert doc.metadata["source"] == "wiki"


class TestStreamChunk:
    def test_text_chunk(self):
        chunk = StreamChunk(type=ChunkType.TEXT, text="hello")
        assert chunk.text == "hello"

    def test_done_chunk(self):
        chunk = StreamChunk(type=ChunkType.DONE)
        assert chunk.type == ChunkType.DONE
        assert chunk.text is None
