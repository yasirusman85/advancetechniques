"""
tank.observability — Tracing, logging, and debugging for AI workflows.

Features:
  - Span-based tracing (every LLM call, tool call, retrieval = a span)
  - Token usage tracking across spans
  - Latency measurement
  - Pretty console output
  - Export to JSON for inspection

Usage:
    from tank.observability import Tracer, trace

    tracer = Tracer(name="my_session")

    # Manual span
    with tracer.span("llm_call") as span:
        response = await provider.acomplete(messages)
        span.set_output(response.message.content)
        span.set_usage(response.usage)

    # As decorator
    @trace(tracer)
    async def my_function(...): ...

    # Print trace
    tracer.print()

    # Export
    data = tracer.export()
"""

from __future__ import annotations

import json
import time
import uuid

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Span
# ---------------------------------------------------------------------------


class Span(BaseModel):
    """A single unit of traced work."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str
    kind: str = "generic"  # "llm", "tool", "retrieval", "agent", "generic"
    parent_id: Optional[str] = None
    start_time: float = Field(default_factory=time.time)
    end_time: Optional[float] = None
    input: Optional[Any] = None
    output: Optional[Any] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    # Token tracking
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    # Nested spans
    children: List["Span"] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000

    @property
    def total_tokens(self) -> Optional[int]:
        if self.input_tokens is None and self.output_tokens is None:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)

    @property
    def is_running(self) -> bool:
        return self.end_time is None

    def finish(self, error: Optional[str] = None) -> None:
        self.end_time = time.time()
        if error:
            self.error = error

    def set_input(self, value: Any) -> None:
        self.input = _safe_serialize(value)

    def set_output(self, value: Any) -> None:
        self.output = _safe_serialize(value)

    def set_usage(self, usage: Any) -> None:
        if usage is not None:
            self.input_tokens = getattr(usage, "input_tokens", None)
            self.output_tokens = getattr(usage, "output_tokens", None)

    def set_meta(self, **kwargs: Any) -> None:
        self.metadata.update(kwargs)

    def format(self, indent: int = 0) -> str:
        prefix = "  " * indent
        status = "✓" if not self.error else "✗"
        duration = f"{self.duration_ms:.1f}ms" if self.duration_ms else "running..."
        tokens = f" ({self.total_tokens} tok)" if self.total_tokens else ""
        line = f"{prefix}{status} [{self.kind}] {self.name}  — {duration}{tokens}"
        if self.error:
            line += f"\n{prefix}  ERROR: {self.error}"
        for child in self.children:
            line += "\n" + child.format(indent + 1)
        return line

    def __repr__(self) -> str:
        return f"<Span name={self.name!r} kind={self.kind!r} duration={self.duration_ms}ms>"


# ---------------------------------------------------------------------------
# Active span context manager
# ---------------------------------------------------------------------------


class ActiveSpan:
    """Context manager wrapper around a Span."""

    def __init__(self, span: Span, tracer: "Tracer") -> None:
        self._span = span
        self._tracer = tracer

    def set_input(self, value: Any) -> None:
        self._span.set_input(value)

    def set_output(self, value: Any) -> None:
        self._span.set_output(value)

    def set_usage(self, usage: Any) -> None:
        self._span.set_usage(usage)

    def set_meta(self, **kwargs: Any) -> None:
        self._span.set_meta(**kwargs)

    def set_error(self, error: str) -> None:
        self._span.error = error

    @property
    def id(self) -> str:
        return self._span.id

    def __enter__(self) -> "ActiveSpan":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_val is not None:
            self._span.error = str(exc_val)
        self._span.finish()
        self._tracer._current_span = self._tracer._span_stack[-1] if self._tracer._span_stack else None
        if self._tracer._span_stack:
            self._tracer._span_stack.pop()

    async def __aenter__(self) -> "ActiveSpan":
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


# ---------------------------------------------------------------------------
# Tracer
# ---------------------------------------------------------------------------


class Tracer:
    """
    Collects spans for a single session or workflow run.

    Usage:
        tracer = Tracer(name="chat_session")

        with tracer.span("call_llm", kind="llm") as span:
            resp = await provider.acomplete(messages)
            span.set_output(resp.message.content)
            span.set_usage(resp.usage)

        tracer.print()
    """

    def __init__(self, name: str = "session", verbose: bool = False) -> None:
        self.name = name
        self.session_id = uuid.uuid4().hex[:12]
        self.start_time = time.time()
        self.verbose = verbose
        self._root_spans: List[Span] = []
        self._span_stack: List[Span] = []
        self._current_span: Optional[Span] = None

    def span(
        self,
        name: str,
        kind: str = "generic",
        input: Optional[Any] = None,
    ) -> ActiveSpan:
        """Create and enter a new span. Nests inside the current span if one is active."""
        new_span = Span(
            name=name,
            kind=kind,
            parent_id=self._current_span.id if self._current_span else None,
        )
        if input is not None:
            new_span.set_input(input)

        if self._current_span:
            self._current_span.children.append(new_span)
        else:
            self._root_spans.append(new_span)

        self._span_stack.append(new_span)
        self._current_span = new_span

        if self.verbose:
            indent = "  " * (len(self._span_stack) - 1)
            print(f"{indent}▶ {kind}:{name}")

        return ActiveSpan(new_span, self)

    # ------------------------------------------------------------------
    # Summary helpers
    # ------------------------------------------------------------------

    @property
    def total_duration_ms(self) -> float:
        return (time.time() - self.start_time) * 1000

    @property
    def total_tokens(self) -> int:
        return sum(_sum_tokens(s) for s in self._root_spans)

    @property
    def all_spans(self) -> List[Span]:
        """Flat list of all spans."""
        result: List[Span] = []
        for root in self._root_spans:
            _flatten_spans(root, result)
        return result

    def llm_spans(self) -> List[Span]:
        return [s for s in self.all_spans if s.kind == "llm"]

    def tool_spans(self) -> List[Span]:
        return [s for s in self.all_spans if s.kind == "tool"]

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def print(self) -> None:
        """Pretty-print the trace to stdout."""
        print(f"\n{'='*60}")
        print(f"Trace: {self.name}  [{self.session_id}]")
        print(f"Total time  : {self.total_duration_ms:.1f}ms")
        print(f"Total tokens: {self.total_tokens}")
        print(f"{'='*60}")
        for span in self._root_spans:
            print(span.format())
        print(f"{'='*60}\n")

    def export(self) -> Dict[str, Any]:
        """Export trace as a JSON-serializable dict."""
        return {
            "session_id": self.session_id,
            "name": self.name,
            "start_time": self.start_time,
            "duration_ms": self.total_duration_ms,
            "total_tokens": self.total_tokens,
            "spans": [s.model_dump() for s in self._root_spans],
        }

    def save(self, path: str) -> None:
        """Save trace to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.export(), f, indent=2, default=str)

    def __repr__(self) -> str:
        return (
            f"<Tracer name={self.name!r} "
            f"spans={len(self.all_spans)} "
            f"tokens={self.total_tokens}>"
        )


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------


def trace(
    tracer: Tracer,
    name: Optional[str] = None,
    kind: str = "generic",
):
    """
    Decorator to automatically trace a function.

    Usage:
        @trace(tracer, kind="llm")
        async def call_model(messages): ...
    """
    import functools

    def decorator(fn: Any) -> Any:
        span_name = name or fn.__name__

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            async with tracer.span(span_name, kind=kind) as span:
                result = await fn(*args, **kwargs)
                span.set_output(result)
                return result

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(span_name, kind=kind) as span:
                result = fn(*args, **kwargs)
                span.set_output(result)
                return result

        import asyncio
        return async_wrapper if asyncio.iscoroutinefunction(fn) else sync_wrapper

    return decorator


# ---------------------------------------------------------------------------
# Instrumented provider wrapper
# ---------------------------------------------------------------------------


class TracedProvider:
    """
    Wraps any BaseLLMProvider to automatically emit spans for every call.

    Usage:
        tracer = Tracer()
        provider = TracedProvider(OpenAIProvider(), tracer=tracer)
        # Now all acomplete/astream calls are traced automatically
    """

    def __init__(self, provider: Any, tracer: Tracer) -> None:
        self._provider = provider
        self._tracer = tracer

    @property
    def name(self) -> str:
        return self._provider.name

    async def acomplete(self, messages: List[Any], **kwargs: Any) -> Any:
        async with self._tracer.span(
            f"{self._provider.name}.complete",
            kind="llm",
            input={"messages": len(messages), "model": kwargs.get("model", "default")},
        ) as span:
            resp = await self._provider.acomplete(messages, **kwargs)
            span.set_output(resp.message.content)
            span.set_usage(resp.usage)
            span.set_meta(model=resp.model, latency_ms=resp.latency_ms)
            return resp

    async def astream(self, messages: List[Any], **kwargs: Any) -> Any:
        # For streaming, we track at the span level but still yield chunks
        span = self._tracer.span(
            f"{self._provider.name}.stream",
            kind="llm",
            input={"messages": len(messages)},
        ).__enter__()

        try:
            async for chunk in await self._provider.astream(messages, **kwargs):
                yield chunk
        except Exception as e:
            span.set_error(str(e))
            raise
        finally:
            span.__exit__(None, None, None)

    def complete(self, messages: List[Any], **kwargs: Any) -> Any:
        return self._provider.complete(messages, **kwargs)

    def embed(self, texts: List[str], **kwargs: Any) -> Any:
        return self._provider.embed(texts, **kwargs)

    async def aembed(self, texts: List[str], **kwargs: Any) -> Any:
        return await self._provider.aembed(texts, **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_serialize(value: Any) -> Any:
    """Make a value JSON-safe."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def _sum_tokens(span: Span) -> int:
    total = (span.input_tokens or 0) + (span.output_tokens or 0)
    for child in span.children:
        total += _sum_tokens(child)
    return total


def _flatten_spans(span: Span, result: List[Span]) -> None:
    result.append(span)
    for child in span.children:
        _flatten_spans(child, result)


__all__ = ["Span", "Tracer", "TracedProvider", "trace"]
