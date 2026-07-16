"""
tank.types — Core Pydantic-native types used across the framework.
All public types live here to avoid circular imports.
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


class ChunkType(str, Enum):
    TEXT = "text"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_DELTA = "tool_call_delta"
    TOOL_CALL_END = "tool_call_end"
    USAGE = "usage"
    DONE = "done"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


class ToolCall(BaseModel):
    """A single tool invocation requested by the model."""

    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Result returned from executing a tool."""

    tool_call_id: str
    name: str
    result: Any
    error: Optional[str] = None
    is_error: bool = False


class Message(BaseModel):
    """Unified message type — works across all providers."""

    role: Role
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_result: Optional[ToolResult] = None
    name: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str, tool_calls: Optional[List[ToolCall]] = None) -> "Message":
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls)

    @classmethod
    def tool(cls, result: ToolResult) -> "Message":
        return cls(role=Role.TOOL, content=str(result.result), tool_result=result, name=result.name)


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class StreamChunk(BaseModel):
    """A single chunk emitted during streaming."""

    type: ChunkType
    text: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    tool_arguments_delta: Optional[str] = None
    tool_arguments: Optional[Dict[str, Any]] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Usage & Cost
# ---------------------------------------------------------------------------


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_counts(cls, input_tokens: int, output_tokens: int) -> "Usage":
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )


# ---------------------------------------------------------------------------
# LLM Response
# ---------------------------------------------------------------------------


class LLMResponse(BaseModel):
    """Fully materialized response from an LLM call."""

    id: str = Field(default_factory=lambda: f"resp_{uuid.uuid4().hex[:12]}")
    message: Message
    finish_reason: FinishReason = FinishReason.STOP
    usage: Optional[Usage] = None
    model: str = ""
    provider: str = ""
    latency_ms: Optional[float] = None
    raw: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Tool schema
# ---------------------------------------------------------------------------


class ToolSchema(BaseModel):
    """JSON-schema based tool definition sent to the model."""

    name: str
    description: str
    parameters: Dict[str, Any]  # full JSON Schema object


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class Embedding(BaseModel):
    vector: List[float]
    text: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Documents (RAG)
# ---------------------------------------------------------------------------


class Document(BaseModel):
    """A text document with optional embedding and metadata."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    text: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    score: Optional[float] = None


# ---------------------------------------------------------------------------
# Agent types
# ---------------------------------------------------------------------------


class AgentStep(BaseModel):
    """One step in an agent's reasoning loop."""

    step: int
    thought: Optional[str] = None
    action: Optional[ToolCall] = None
    observation: Optional[ToolResult] = None
    timestamp: float = Field(default_factory=time.time)


class AgentResult(BaseModel):
    """Final result from an agent run."""

    id: str = Field(default_factory=lambda: f"agent_{uuid.uuid4().hex[:12]}")
    output: str
    steps: List[AgentStep] = Field(default_factory=list)
    usage: Optional[Usage] = None
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Base config
# ---------------------------------------------------------------------------


class TankConfig(BaseModel):
    """Base config — subclassed by each component."""

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}
