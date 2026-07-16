"""
tank.tools — Tool definition, registration, and execution.

Tools are ordinary Python functions decorated with @tool. The decorator
automatically builds a ToolSchema from the function signature and docstring.

Usage:
    from tank.tools import tool

    @tool
    def get_weather(city: str, units: str = "celsius") -> str:
        \"\"\"Get current weather for a city.

        :param city: The city name.
        :param units: Temperature units (celsius or fahrenheit).
        \"\"\"
        return f"It's 22°C in {city}"

    # Use with agent
    agent = ReActAgent(provider=..., tools=[get_weather])
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, Dict, List, Optional, Union

from pydantic import BaseModel

from tank.types import ToolCall, ToolResult, ToolSchema


class Tool:
    """
    Wraps a callable with its schema. Created by the @tool decorator.
    Supports sync and async callables transparently.
    """

    def __init__(
        self,
        fn: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
        schema: Optional[ToolSchema] = None,
    ) -> None:
        self.fn = fn
        self._is_async = asyncio.iscoroutinefunction(fn)
        self.schema = schema or _build_schema(fn, name, description)

    @property
    def name(self) -> str:
        return self.schema.name

    async def aexecute(self, call: ToolCall) -> ToolResult:
        """Execute the tool and return a ToolResult (async-safe)."""
        try:
            if self._is_async:
                result = await self.fn(**call.arguments)
            else:
                result = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self.fn(**call.arguments)
                )
            return ToolResult(
                tool_call_id=call.id,
                name=self.name,
                result=result,
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=self.name,
                result=None,
                error=str(exc),
                is_error=True,
            )

    def execute(self, call: ToolCall) -> ToolResult:
        """Synchronous execution wrapper."""
        return asyncio.run(self.aexecute(call))

    def __repr__(self) -> str:
        return f"<Tool name={self.name!r}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


class ToolRegistry:
    """A named collection of tools — passed to an agent or retrieved by name."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def schemas(self) -> List[ToolSchema]:
        return [t.schema for t in self._tools.values()]

    def tools(self) -> List[Tool]:
        return list(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"<ToolRegistry tools={list(self._tools.keys())!r}>"


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------


def tool(
    fn: Optional[Callable] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Union[Tool, Callable]:
    """
    Decorator that turns a function into a tank Tool.

    Can be used bare or with arguments:
        @tool
        def my_tool(...): ...

        @tool(name="my_tool", description="Does something")
        def my_tool(...): ...
    """
    if fn is not None:
        # Called as @tool without arguments
        return Tool(fn, name=name, description=description)

    # Called as @tool(...) with arguments
    def wrapper(f: Callable) -> Tool:
        return Tool(f, name=name, description=description)

    return wrapper


# ---------------------------------------------------------------------------
# Schema builder
# ---------------------------------------------------------------------------


def _build_schema(
    fn: Callable,
    override_name: Optional[str] = None,
    override_description: Optional[str] = None,
) -> ToolSchema:
    """Introspect a function to build a ToolSchema."""
    sig = inspect.signature(fn)
    raw_doc = fn.__doc__ or ""
    short_desc, param_docs = _parse_docstring(raw_doc)

    properties: Dict[str, Any] = {}
    required: List[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue

        ann = param.annotation
        json_type, extra = _annotation_to_json_schema(ann)
        prop: Dict[str, Any] = {"type": json_type, **extra}

        if param_name in param_docs:
            prop["description"] = param_docs[param_name]

        # Handle default values
        if param.default is not inspect.Parameter.empty:
            prop["default"] = param.default
        else:
            required.append(param_name)

        properties[param_name] = prop

    return ToolSchema(
        name=override_name or fn.__name__,
        description=override_description or short_desc or fn.__name__,
        parameters={
            "type": "object",
            "properties": properties,
            "required": required,
        },
    )


def _parse_docstring(doc: str) -> tuple[str, Dict[str, str]]:
    """Very lightweight docstring parser (no extra deps needed)."""
    lines = doc.strip().splitlines()
    if not lines:
        return "", {}

    short_desc = lines[0].strip()
    param_docs: Dict[str, str] = {}

    for line in lines[1:]:
        line = line.strip()
        # Support :param name: desc  and  Args:\n    name: desc
        if line.startswith(":param "):
            parts = line[7:].split(":", 1)
            if len(parts) == 2:
                param_docs[parts[0].strip()] = parts[1].strip()
        elif ":" in line and not line.startswith(":"):
            # Google-style  param_name: description
            parts = line.split(":", 1)
            candidate = parts[0].strip()
            if candidate and " " not in candidate:
                param_docs[candidate] = parts[1].strip()

    return short_desc, param_docs


def _annotation_to_json_schema(ann: Any) -> tuple[str, Dict[str, Any]]:
    """Convert Python type annotation to (json_type, extra_schema_props)."""

    if ann is inspect.Parameter.empty:
        return "string", {}

    origin = getattr(ann, "__origin__", None)
    args = getattr(ann, "__args__", ())

    # Optional[X] → unwrap
    if origin is Union:
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            return _annotation_to_json_schema(non_none[0])
        return "string", {}

    if ann is str:
        return "string", {}
    if ann is int:
        return "integer", {}
    if ann is float:
        return "number", {}
    if ann is bool:
        return "boolean", {}
    if ann is list or origin is list:
        if args:
            item_type, _ = _annotation_to_json_schema(args[0])
            return "array", {"items": {"type": item_type}}
        return "array", {}
    if ann is dict or origin is dict:
        return "object", {}

    # Pydantic model → inline JSON schema
    try:
        if issubclass(ann, BaseModel):
            return "object", {"properties": ann.model_json_schema()}
    except TypeError:
        pass

    return "string", {}
