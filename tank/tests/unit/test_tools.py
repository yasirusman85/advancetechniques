"""
tests/unit/test_tools.py — Tool decorator and schema building tests
"""

import pytest
from tank.tools import tool, Tool, ToolRegistry, _build_schema
from tank.types import ToolCall, ToolResult


# --- Sample tools ---

@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    :param a: First number.
    :param b: Second number.
    """
    return a + b


@tool
def greet(name: str, greeting: str = "Hello") -> str:
    """Greet a person.

    :param name: Person's name.
    :param greeting: Greeting word.
    """
    return f"{greeting}, {name}!"


@tool(name="custom_name", description="Custom description")
def original_name() -> str:
    """Original docstring."""
    return "result"


@tool
async def async_tool(x: int) -> int:
    """Async tool that doubles input.

    :param x: Input value.
    """
    return x * 2


class TestToolDecorator:
    def test_creates_tool(self):
        assert isinstance(add, Tool)

    def test_name(self):
        assert add.name == "add"

    def test_custom_name(self):
        assert original_name.name == "custom_name"

    def test_custom_description(self):
        assert original_name.schema.description == "Custom description"

    def test_is_async_detected(self):
        assert add._is_async is False
        assert async_tool._is_async is True

    def test_still_callable(self):
        assert add(2, 3) == 5


class TestToolSchema:
    def test_required_params(self):
        schema = add.schema
        assert "a" in schema.parameters["required"]
        assert "b" in schema.parameters["required"]

    def test_optional_default(self):
        schema = greet.schema
        assert "greeting" not in schema.parameters["required"]
        assert "name" in schema.parameters["required"]

    def test_types(self):
        schema = add.schema
        assert schema.parameters["properties"]["a"]["type"] == "integer"

    def test_description_from_docstring(self):
        schema = add.schema
        assert "Add" in schema.description


class TestToolExecution:
    @pytest.mark.asyncio
    async def test_execute_sync_tool(self):
        call = ToolCall(id="call_1", name="add", arguments={"a": 5, "b": 3})
        result = await add.aexecute(call)
        assert result.result == 8
        assert result.is_error is False

    @pytest.mark.asyncio
    async def test_execute_async_tool(self):
        call = ToolCall(id="call_2", name="async_tool", arguments={"x": 7})
        result = await async_tool.aexecute(call)
        assert result.result == 14

    @pytest.mark.asyncio
    async def test_tool_error_handling(self):
        @tool
        def fails() -> str:
            """Always fails."""
            raise RuntimeError("Something went wrong")

        call = ToolCall(id="call_3", name="fails", arguments={})
        result = await fails.aexecute(call)
        assert result.is_error is True
        assert "Something went wrong" in result.error


class TestToolRegistry:
    def test_register_and_get(self):
        registry = ToolRegistry()
        registry.register(add)
        assert "add" in registry
        assert registry.get("add") is add

    def test_missing_tool(self):
        registry = ToolRegistry()
        assert registry.get("nonexistent") is None

    def test_schemas(self):
        registry = ToolRegistry()
        registry.register(add)
        registry.register(greet)
        schemas = registry.schemas()
        assert len(schemas) == 2
        names = {s.name for s in schemas}
        assert {"add", "greet"} == names

    def test_len(self):
        registry = ToolRegistry()
        registry.register(add)
        assert len(registry) == 1
