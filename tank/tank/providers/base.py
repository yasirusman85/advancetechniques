"""
tank.providers.base — Abstract provider interface.

All LLM providers implement BaseLLMProvider. The framework never calls
provider-specific APIs directly — it always goes through this interface.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, List, Optional

from tank.types import (
    LLMResponse,
    Message,
    StreamChunk,
    ToolSchema,
)


class BaseLLMProvider(ABC):
    """
    Abstract base for all LLM providers.

    Subclasses must implement:
      - acomplete()   — async, returns LLMResponse
      - astream()     — async, yields StreamChunk

    Sync wrappers (complete / stream) are provided automatically via asyncio.
    """

    name: str = "base"

    # ------------------------------------------------------------------
    # Abstract async interface (implement these)
    # ------------------------------------------------------------------

    @abstractmethod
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
        """Send messages and return a fully materialized response."""
        ...

    @abstractmethod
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
        """Stream response chunks as an async generator."""
        ...

    # ------------------------------------------------------------------
    # Sync wrappers (auto-generated — no need to override)
    # ------------------------------------------------------------------

    def complete(
        self,
        messages: List[Message],
        **kwargs: Any,
    ) -> LLMResponse:
        """Synchronous wrapper around acomplete."""
        return _run_sync(self.acomplete(messages, **kwargs))

    def stream(
        self,
        messages: List[Message],
        **kwargs: Any,
    ) -> "SyncStreamIterator":
        """Synchronous wrapper around astream — returns an iterable of StreamChunk."""
        return SyncStreamIterator(self.astream(messages, **kwargs))

    # ------------------------------------------------------------------
    # Optional: embedding support
    # ------------------------------------------------------------------

    async def aembed(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        raise NotImplementedError(f"{self.name} does not support embeddings")

    def embed(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        return _run_sync(self.aembed(texts, **kwargs))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r}>"


class SyncStreamIterator:
    """Wraps an async generator so it can be iterated synchronously."""

    def __init__(self, coro: Any) -> None:
        self._coro = coro
        self._loop = asyncio.new_event_loop()
        self._agen: Optional[Any] = None

    def __iter__(self) -> "SyncStreamIterator":
        self._agen = self._loop.run_until_complete(self._coro)
        return self

    def __next__(self) -> StreamChunk:
        try:
            return self._loop.run_until_complete(self._agen.__anext__())
        except StopAsyncIteration:
            self._loop.close()
            raise StopIteration

    def __del__(self) -> None:
        if not self._loop.is_closed():
            self._loop.close()


def _run_sync(coro: Any) -> Any:
    """Run a coroutine synchronously, handling existing event loops."""
    try:
        loop = asyncio.get_running_loop()
        # We're inside an async context — use a thread to avoid deadlock
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(asyncio.run, coro)
            return future.result()
    except RuntimeError:
        # No running loop — safe to use asyncio.run
        return asyncio.run(coro)
