"""
tank.utils — Common utilities used across the framework.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Iterator, List, Optional, TypeVar

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Async utilities
# ---------------------------------------------------------------------------


async def collect_stream(
    stream: AsyncIterator[Any],
    on_chunk: Optional[Any] = None,
) -> List[Any]:
    """
    Drain an async iterator into a list. Optionally calls on_chunk(chunk)
    for each item (useful for printing progress while buffering).
    """
    chunks: List[Any] = []
    async for chunk in stream:
        chunks.append(chunk)
        if on_chunk:
            on_chunk(chunk)
    return chunks


async def stream_to_text(
    stream: AsyncIterator[Any],
    print_live: bool = False,
) -> str:
    """
    Consume a StreamChunk async iterator and return the full text.

    Args:
        stream:     Async iterator of StreamChunk.
        print_live: If True, print text chunks as they arrive.
    """
    from tank.types import ChunkType

    parts: List[str] = []
    async for chunk in stream:
        if chunk.type == ChunkType.TEXT and chunk.text:
            parts.append(chunk.text)
            if print_live:
                print(chunk.text, end="", flush=True)

    if print_live:
        print()  # newline at end

    return "".join(parts)


def run_sync(coro: Any) -> Any:
    """Run a coroutine synchronously."""
    from tank.providers.base import _run_sync
    return _run_sync(coro)


# ---------------------------------------------------------------------------
# Token counting (rough estimates without tiktoken)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str, model: str = "gpt-4") -> int:
    """
    Rough token estimate: ~4 chars per token for English text.
    For accurate counts, use tiktoken or the provider's own counter.
    """
    return max(1, len(text) // 4)


def estimate_messages_tokens(messages: List[Any]) -> int:
    """Estimate total tokens for a list of Message objects."""
    total = 0
    for msg in messages:
        if msg.content:
            total += estimate_tokens(msg.content)
        if msg.tool_calls:
            for tc in msg.tool_calls:
                total += estimate_tokens(tc.name)
                total += estimate_tokens(json.dumps(tc.arguments))
    return total


# ---------------------------------------------------------------------------
# Retry with exponential backoff
# ---------------------------------------------------------------------------


async def retry(
    coro_fn: Any,
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff: float = 2.0,
    retryable_exceptions: tuple = (Exception,),
) -> Any:
    """
    Retry an async callable with exponential backoff.

    Args:
        coro_fn:                A zero-argument callable that returns a coroutine.
        max_retries:            Maximum number of retry attempts.
        initial_delay:          Initial delay in seconds.
        backoff:                Multiplier applied to delay after each attempt.
        retryable_exceptions:   Only retry on these exception types.
    """
    delay = initial_delay
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            return await coro_fn()
        except retryable_exceptions as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            await asyncio.sleep(delay)
            delay *= backoff

    raise RuntimeError(f"All {max_retries + 1} attempts failed. Last error: {last_exc}") from last_exc


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def batched(items: List[T], size: int) -> Iterator[List[T]]:
    """Yield successive chunks of `size` from `items`."""
    for i in range(0, len(items), size):
        yield items[i: i + size]


# ---------------------------------------------------------------------------
# Pretty printing for development
# ---------------------------------------------------------------------------


def pretty_messages(messages: List[Any]) -> str:
    """Format a list of Messages for readable debugging output."""
    lines = []
    for msg in messages:
        role = msg.role.value.upper()
        content = msg.content or ""
        lines.append(f"[{role}] {content[:200]}{'...' if len(content) > 200 else ''}")
        if msg.tool_calls:
            for tc in msg.tool_calls:
                lines.append(f"  → Tool call: {tc.name}({tc.arguments})")
        if msg.tool_result:
            tr = msg.tool_result
            status = "ERROR" if tr.is_error else "OK"
            lines.append(f"  ← Tool result [{status}]: {str(tr.result)[:100]}")
    return "\n".join(lines)


__all__ = [
    "collect_stream",
    "stream_to_text",
    "run_sync",
    "estimate_tokens",
    "estimate_messages_tokens",
    "retry",
    "batched",
    "pretty_messages",
]
