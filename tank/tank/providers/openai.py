"""
tank.providers.openai — OpenAI provider (GPT-4o, GPT-4, GPT-3.5, etc.)

Install extra: pip install tank[openai]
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


class OpenAIProvider(BaseLLMProvider):
    """
    OpenAI chat completions provider.

    Usage:
        provider = OpenAIProvider(api_key="sk-...", default_model="gpt-4o")
        response = await provider.acomplete([Message.user("Hello")])
    """

    name = "openai"
    DEFAULT_MODEL = "gpt-4o"

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = DEFAULT_MODEL,
        base_url: Optional[str] = None,
        organization: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError(
                "openai package is required. Install with: pip install tank[openai]"
            )

        import os
        self._client = AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url,
            organization=organization,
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
        oai_messages = [_to_openai_message(m) for m in messages]
        oai_tools = [_to_openai_tool(t) for t in tools] if tools else None

        start = time.perf_counter()
        resp = await self._client.chat.completions.create(
            model=model,
            messages=oai_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=oai_tools or None,
            stop=stop,
            **kwargs,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        choice = resp.choices[0]
        message = _from_openai_message(choice.message)
        finish_reason = _map_finish_reason(choice.finish_reason)
        usage = Usage.from_counts(
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
        ) if resp.usage else None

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
        oai_messages = [_to_openai_message(m) for m in messages]
        oai_tools = [_to_openai_tool(t) for t in tools] if tools else None

        # Track partial tool calls
        tool_accumulators: Dict[int, Dict[str, Any]] = {}

        async with self._client.chat.completions.stream(
            model=model,
            messages=oai_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=oai_tools or None,
            stop=stop,
            stream_options={"include_usage": True},
            **kwargs,
        ) as stream:
            async for event in stream:
                # Usage event
                if hasattr(event, "usage") and event.usage and not event.choices:
                    yield StreamChunk(
                        type=ChunkType.USAGE,
                        input_tokens=event.usage.prompt_tokens,
                        output_tokens=event.usage.completion_tokens,
                    )
                    continue

                if not event.choices:
                    continue

                delta = event.choices[0].delta

                # Text chunk
                if delta.content:
                    yield StreamChunk(type=ChunkType.TEXT, text=delta.content)

                # Tool call chunks
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tool_accumulators:
                            tool_accumulators[idx] = {
                                "id": tc_delta.id or f"call_{idx}",
                                "name": "",
                                "arguments": "",
                            }
                            yield StreamChunk(
                                type=ChunkType.TOOL_CALL_START,
                                tool_call_id=tc_delta.id or f"call_{idx}",
                                tool_name=tc_delta.function.name or "",
                            )

                        acc = tool_accumulators[idx]
                        if tc_delta.function.name:
                            acc["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            acc["arguments"] += tc_delta.function.arguments
                            yield StreamChunk(
                                type=ChunkType.TOOL_CALL_DELTA,
                                tool_call_id=acc["id"],
                                tool_arguments_delta=tc_delta.function.arguments,
                            )

                # Finish reason signals end of a tool call
                finish = event.choices[0].finish_reason
                if finish == "tool_calls":
                    for acc in tool_accumulators.values():
                        try:
                            parsed_args = json.loads(acc["arguments"])
                        except json.JSONDecodeError:
                            parsed_args = {}
                        yield StreamChunk(
                            type=ChunkType.TOOL_CALL_END,
                            tool_call_id=acc["id"],
                            tool_name=acc["name"],
                            tool_arguments=parsed_args,
                        )

        yield StreamChunk(type=ChunkType.DONE)

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def aembed(
        self,
        texts: List[str],
        model: str = "text-embedding-3-small",
        **kwargs: Any,
    ) -> List[List[float]]:
        resp = await self._client.embeddings.create(
            input=texts,
            model=model,
            **kwargs,
        )
        return [item.embedding for item in resp.data]


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def _to_openai_message(msg: Message) -> Dict[str, Any]:
    """Convert tank Message → OpenAI message dict."""
    if msg.role == Role.TOOL:
        return {
            "role": "tool",
            "tool_call_id": msg.tool_result.tool_call_id,
            "content": str(msg.tool_result.result) if not msg.tool_result.is_error
                       else f"Error: {msg.tool_result.error}",
        }
    out: Dict[str, Any] = {"role": msg.role.value, "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in msg.tool_calls
        ]
    return out


def _from_openai_message(msg: Any) -> Message:
    """Convert OpenAI message object → tank Message."""
    tool_calls = None
    if msg.tool_calls:
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments or "{}"),
            )
            for tc in msg.tool_calls
        ]
    return Message(
        role=Role.ASSISTANT,
        content=msg.content or "",
        tool_calls=tool_calls,
    )


def _to_openai_tool(schema: ToolSchema) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": schema.name,
            "description": schema.description,
            "parameters": schema.parameters,
        },
    }


def _map_finish_reason(reason: Optional[str]) -> FinishReason:
    mapping = {
        "stop": FinishReason.STOP,
        "length": FinishReason.LENGTH,
        "tool_calls": FinishReason.TOOL_CALLS,
        "content_filter": FinishReason.CONTENT_FILTER,
    }
    return mapping.get(reason or "", FinishReason.STOP)
