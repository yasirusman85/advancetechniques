"""
tank.providers.anthropic — Anthropic provider (Claude 3.x, Claude Sonnet, etc.)

Install extra: pip install tank[anthropic]
"""

from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from tank.providers.base import BaseLLMProvider
from tank.types import (
    ChunkType,
    FinishReason,
    LLMResponse,
    Message,
    Role,
    StreamChunk,
    ToolCall,
    ToolSchema,
    Usage,
)


class AnthropicProvider(BaseLLMProvider):
    """
    Anthropic Claude provider.

    Usage:
        provider = AnthropicProvider(api_key="sk-ant-...", default_model="claude-3-5-sonnet-20241022")
        response = await provider.acomplete([Message.user("Hello")])
    """

    name = "anthropic"
    DEFAULT_MODEL = "claude-3-5-sonnet-20241022"

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "anthropic package is required. Install with: pip install tank[anthropic]"
            )

        import os
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            timeout=timeout,
            max_retries=max_retries,
        )
        self.default_model = default_model

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    async def acomplete(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[ToolSchema]] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        model = model or self.default_model
        system_prompt, ant_messages = _to_anthropic_messages(messages)
        ant_tools = [_to_anthropic_tool(t) for t in tools] if tools else None

        start = time.perf_counter()
        resp = await self._client.messages.create(
            model=model,
            system=system_prompt or "",
            messages=ant_messages,
            max_tokens=max_tokens or 4096,
            temperature=temperature,
            tools=ant_tools or [],
            stop_sequences=stop or [],
            **kwargs,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        message = _from_anthropic_message(resp)
        finish_reason = _map_finish_reason(resp.stop_reason)
        usage = Usage.from_counts(
            resp.usage.input_tokens,
            resp.usage.output_tokens,
        )

        return LLMResponse(
            id=resp.id,
            message=message,
            finish_reason=finish_reason,
            usage=usage,
            model=model,
            provider=self.name,
            latency_ms=latency_ms,
            raw=resp.model_dump(),
        )

    async def astream(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[ToolSchema]] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        model = model or self.default_model
        system_prompt, ant_messages = _to_anthropic_messages(messages)
        ant_tools = [_to_anthropic_tool(t) for t in tools] if tools else None

        # Accumulate tool use
        current_tool_id: Optional[str] = None
        current_tool_name: Optional[str] = None
        current_tool_input: str = ""

        async with self._client.messages.stream(
            model=model,
            system=system_prompt or "",
            messages=ant_messages,
            max_tokens=max_tokens or 4096,
            temperature=temperature,
            tools=ant_tools or [],
            stop_sequences=stop or [],
            **kwargs,
        ) as stream:
            async for event in stream:
                etype = event.type

                if etype == "content_block_start":
                    block = event.content_block
                    if block.type == "tool_use":
                        current_tool_id = block.id
                        current_tool_name = block.name
                        current_tool_input = ""
                        yield StreamChunk(
                            type=ChunkType.TOOL_CALL_START,
                            tool_call_id=block.id,
                            tool_name=block.name,
                        )

                elif etype == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        yield StreamChunk(type=ChunkType.TEXT, text=delta.text)
                    elif delta.type == "input_json_delta":
                        current_tool_input += delta.partial_json
                        yield StreamChunk(
                            type=ChunkType.TOOL_CALL_DELTA,
                            tool_call_id=current_tool_id,
                            tool_arguments_delta=delta.partial_json,
                        )

                elif etype == "content_block_stop":
                    if current_tool_id:
                        try:
                            parsed = json.loads(current_tool_input)
                        except json.JSONDecodeError:
                            parsed = {}
                        yield StreamChunk(
                            type=ChunkType.TOOL_CALL_END,
                            tool_call_id=current_tool_id,
                            tool_name=current_tool_name,
                            tool_arguments=parsed,
                        )
                        current_tool_id = None
                        current_tool_name = None
                        current_tool_input = ""

                elif etype == "message_delta":
                    if hasattr(event, "usage") and event.usage:
                        yield StreamChunk(
                            type=ChunkType.USAGE,
                            output_tokens=event.usage.output_tokens,
                        )

                elif etype == "message_start":
                    if hasattr(event.message, "usage") and event.message.usage:
                        yield StreamChunk(
                            type=ChunkType.USAGE,
                            input_tokens=event.message.usage.input_tokens,
                        )

        yield StreamChunk(type=ChunkType.DONE)


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def _to_anthropic_messages(
    messages: List[Message],
) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """Split out system prompt and convert to Anthropic format."""
    system_prompt: Optional[str] = None
    ant_messages: List[Dict[str, Any]] = []

    for msg in messages:
        if msg.role == Role.SYSTEM:
            system_prompt = msg.content
            continue

        if msg.role == Role.USER:
            ant_messages.append({"role": "user", "content": msg.content or ""})

        elif msg.role == Role.ASSISTANT:
            content: List[Any] = []
            if msg.content:
                content.append({"type": "text", "text": msg.content})
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    content.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
            ant_messages.append({"role": "assistant", "content": content or msg.content or ""})

        elif msg.role == Role.TOOL:
            tr = msg.tool_result
            ant_messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tr.tool_call_id,
                    "content": str(tr.result) if not tr.is_error else f"Error: {tr.error}",
                    "is_error": tr.is_error,
                }],
            })

    return system_prompt, ant_messages


def _from_anthropic_message(resp: Any) -> Message:
    tool_calls: Optional[list] = None
    text_parts: List[str] = []

    for block in resp.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            if tool_calls is None:
                tool_calls = []
            tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))

    return Message(
        role=Role.ASSISTANT,
        content="\n".join(text_parts) if text_parts else None,
        tool_calls=tool_calls,
    )


def _to_anthropic_tool(schema: ToolSchema) -> Dict[str, Any]:
    return {
        "name": schema.name,
        "description": schema.description,
        "input_schema": schema.parameters,
    }


def _map_finish_reason(stop_reason: Optional[str]) -> FinishReason:
    mapping = {
        "end_turn": FinishReason.STOP,
        "max_tokens": FinishReason.LENGTH,
        "tool_use": FinishReason.TOOL_CALLS,
        "stop_sequence": FinishReason.STOP,
    }
    return mapping.get(stop_reason or "", FinishReason.STOP)
