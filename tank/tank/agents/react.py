"""
tank.agents.react — ReAct (Reasoning + Acting) agent.

The ReAct agent alternates between:
  1. Thinking — generating reasoning and deciding which tool to call
  2. Acting   — executing the selected tool
  3. Observing — injecting the tool result back into context

Loop continues until the model produces a final answer (no tool calls)
or max_steps is reached.

Usage:
    agent = ReActAgent(
        provider=OpenAIProvider(),
        tools=[search_web, get_weather],
        system_prompt="You are a helpful assistant.",
        max_steps=10,
    )

    # Async
    result = await agent.arun("What is the weather in Paris?")

    # Sync
    result = agent.run("What is the weather in Paris?")

    # Streaming (yields chunks as agent reasons and acts)
    async for chunk in agent.astream("..."):
        print(chunk)
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional, Union

from tank.providers.base import BaseLLMProvider, _run_sync
from tank.tools import Tool, ToolRegistry
from tank.types import (
    AgentResult,
    AgentStep,
    ChunkType,
    Message,
    StreamChunk,
    ToolCall,
    ToolResult,
    Usage,
)

DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools.
When you need information or need to perform an action, use the available tools.
Think step by step. When you have enough information to answer, respond directly without using any tools."""


class ReActAgent:
    """
    ReAct-style agent with tool calling support.

    Supports both streaming and non-streaming execution, sync and async.
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        tools: Optional[List[Union[Tool, Any]]] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        max_steps: int = 10,
        verbose: bool = False,
    ) -> None:
        self.provider = provider
        self.system_prompt = system_prompt
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_steps = max_steps
        self.verbose = verbose

        # Build tool registry
        self._registry = ToolRegistry()
        for t in (tools or []):
            if isinstance(t, Tool):
                self._registry.register(t)
            else:
                # Plain callable — wrap it
                from tank.tools import tool as tool_decorator
                self._registry.register(tool_decorator(t))

    # ------------------------------------------------------------------
    # Public async interface
    # ------------------------------------------------------------------

    async def arun(
        self,
        query: str,
        history: Optional[List[Message]] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Run the agent and return a final AgentResult."""
        messages = self._build_messages(query, history)
        steps: List[AgentStep] = []
        total_usage = Usage()
        step_num = 0

        while step_num < self.max_steps:
            step_num += 1
            if self.verbose:
                print(f"\n[ReAct] Step {step_num}/{self.max_steps}")

            # Call LLM
            resp = await self.provider.acomplete(
                messages,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                tools=self._registry.schemas() if self._registry else None,
                **kwargs,
            )

            # Accumulate usage
            if resp.usage:
                total_usage = Usage.from_counts(
                    total_usage.input_tokens + resp.usage.input_tokens,
                    total_usage.output_tokens + resp.usage.output_tokens,
                )

            assistant_msg = resp.message
            messages.append(assistant_msg)

            # No tool calls → final answer
            if not assistant_msg.tool_calls:
                return AgentResult(
                    output=assistant_msg.content or "",
                    steps=steps,
                    usage=total_usage,
                    success=True,
                )

            # Execute tool calls
            step = AgentStep(
                step=step_num,
                thought=assistant_msg.content,
                action=assistant_msg.tool_calls[0],
            )

            tool_results: List[ToolResult] = []
            for tc in assistant_msg.tool_calls:
                tool_obj = self._registry.get(tc.name)
                if tool_obj is None:
                    result = ToolResult(
                        tool_call_id=tc.id,
                        name=tc.name,
                        result=None,
                        error=f"Tool '{tc.name}' not found.",
                        is_error=True,
                    )
                else:
                    if self.verbose:
                        print(f"[ReAct] Calling tool: {tc.name}({tc.arguments})")
                    result = await tool_obj.aexecute(tc)

                tool_results.append(result)
                messages.append(Message.tool(result))

            step.observation = tool_results[0] if tool_results else None
            steps.append(step)

            if self.verbose and tool_results:
                print(f"[ReAct] Tool result: {tool_results[0].result}")

        # Max steps exceeded
        return AgentResult(
            output=messages[-1].content or "Maximum steps reached without a final answer.",
            steps=steps,
            usage=total_usage,
            success=False,
            error=f"Max steps ({self.max_steps}) exceeded.",
        )

    async def astream(
        self,
        query: str,
        history: Optional[List[Message]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream agent execution. Yields StreamChunks including:
        - TEXT chunks as the model reasons
        - TOOL_CALL_* chunks when a tool is invoked
        - A final TEXT chunk with the answer
        """
        messages = self._build_messages(query, history)
        step_num = 0

        while step_num < self.max_steps:
            step_num += 1

            # Collect streaming chunks; detect tool calls
            text_content = ""
            tool_call_accumulator: Dict[str, Dict[str, Any]] = {}
            ordered_tool_calls: List[str] = []

            async for chunk in await self.provider.astream(
                messages,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                tools=self._registry.schemas() if self._registry else None,
                **kwargs,
            ):
                # Always yield to caller so they see live output
                yield chunk

                # Track what happened
                if chunk.type == ChunkType.TEXT and chunk.text:
                    text_content += chunk.text
                elif chunk.type == ChunkType.TOOL_CALL_START:
                    tool_call_accumulator[chunk.tool_call_id] = {
                        "id": chunk.tool_call_id,
                        "name": chunk.tool_name or "",
                        "arguments": {},
                    }
                    ordered_tool_calls.append(chunk.tool_call_id)
                elif chunk.type == ChunkType.TOOL_CALL_END:
                    if chunk.tool_call_id in tool_call_accumulator:
                        tool_call_accumulator[chunk.tool_call_id]["arguments"] = (
                            chunk.tool_arguments or {}
                        )

            # Build the assistant message from what we collected
            tool_calls = None
            if ordered_tool_calls:
                tool_calls = [
                    ToolCall(
                        id=tid,
                        name=tool_call_accumulator[tid]["name"],
                        arguments=tool_call_accumulator[tid]["arguments"],
                    )
                    for tid in ordered_tool_calls
                    if tid in tool_call_accumulator
                ]

            assistant_msg = Message.assistant(text_content, tool_calls=tool_calls)
            messages.append(assistant_msg)

            # No tool calls → done
            if not tool_calls:
                return

            # Execute tools and yield special observation chunks
            for tc in tool_calls:
                tool_obj = self._registry.get(tc.name)
                if tool_obj is None:
                    result = ToolResult(
                        tool_call_id=tc.id,
                        name=tc.name,
                        result=None,
                        error=f"Tool '{tc.name}' not found.",
                        is_error=True,
                    )
                else:
                    result = await tool_obj.aexecute(tc)

                messages.append(Message.tool(result))
                # Yield an "observation" as a text chunk so callers can render it
                obs_text = (
                    f"\n[Tool: {result.name}] → {result.result}"
                    if not result.is_error
                    else f"\n[Tool: {result.name}] Error: {result.error}"
                )
                yield StreamChunk(type=ChunkType.TEXT, text=obs_text)

    # ------------------------------------------------------------------
    # Sync wrappers
    # ------------------------------------------------------------------

    def run(self, query: str, **kwargs: Any) -> AgentResult:
        return _run_sync(self.arun(query, **kwargs))

    def stream(self, query: str, **kwargs: Any) -> Any:
        """Synchronous streaming — returns an iterable."""
        from tank.providers.base import SyncStreamIterator
        return SyncStreamIterator(self.astream(query, **kwargs))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        query: str,
        history: Optional[List[Message]] = None,
    ) -> List[Message]:
        messages: List[Message] = [Message.system(self.system_prompt)]
        if history:
            messages.extend(history)
        messages.append(Message.user(query))
        return messages

    def __repr__(self) -> str:
        return (
            f"<ReActAgent provider={self.provider.name!r} "
            f"tools={list(self._registry._tools.keys())!r} "
            f"max_steps={self.max_steps}>"
        )
