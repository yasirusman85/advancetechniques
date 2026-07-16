"""
tests/unit/test_observability.py — Tracer and span tests
"""

import time
import pytest
from tank.observability import Tracer, Span, trace


class TestSpan:
    def test_duration_after_finish(self):
        span = Span(name="test")
        time.sleep(0.01)
        span.finish()
        assert span.duration_ms is not None
        assert span.duration_ms > 0

    def test_error_on_finish(self):
        span = Span(name="test")
        span.finish(error="Something failed")
        assert span.error == "Something failed"

    def test_set_usage(self):
        from tank.types import Usage
        span = Span(name="llm")
        usage = Usage.from_counts(100, 50)
        span.set_usage(usage)
        assert span.input_tokens == 100
        assert span.output_tokens == 50
        assert span.total_tokens == 150

    def test_format_no_error(self):
        span = Span(name="my_span", kind="llm")
        span.finish()
        text = span.format()
        assert "my_span" in text
        assert "llm" in text

    def test_format_with_error(self):
        span = Span(name="failing", kind="tool")
        span.finish(error="oops")
        text = span.format()
        assert "oops" in text


class TestTracer:
    def test_basic_span(self):
        tracer = Tracer(name="test")
        with tracer.span("op1") as s:
            s.set_input("some input")
            s.set_output("some output")
        assert len(tracer._root_spans) == 1
        assert tracer._root_spans[0].name == "op1"

    def test_nested_spans(self):
        tracer = Tracer(name="test")
        with tracer.span("outer") as outer:
            with tracer.span("inner") as inner:
                inner.set_meta(key="val")
        root = tracer._root_spans[0]
        assert len(root.children) == 1
        assert root.children[0].name == "inner"

    def test_all_spans_flat(self):
        tracer = Tracer(name="test")
        with tracer.span("a"):
            with tracer.span("b"):
                with tracer.span("c"):
                    pass
        spans = tracer.all_spans
        names = {s.name for s in spans}
        assert {"a", "b", "c"} == names

    def test_total_tokens(self):
        from tank.types import Usage
        tracer = Tracer(name="test")
        with tracer.span("llm1", kind="llm") as s:
            s.set_usage(Usage.from_counts(100, 50))
        with tracer.span("llm2", kind="llm") as s:
            s.set_usage(Usage.from_counts(200, 100))
        assert tracer.total_tokens == 450

    def test_error_captured_from_exception(self):
        tracer = Tracer(name="test")
        try:
            with tracer.span("failing") as s:
                raise ValueError("test error")
        except ValueError:
            pass
        span = tracer._root_spans[0]
        assert span.error == "test error"

    def test_export_json_serializable(self):
        import json
        tracer = Tracer(name="test")
        with tracer.span("op"):
            pass
        data = tracer.export()
        # Should not raise
        json.dumps(data, default=str)

    @pytest.mark.asyncio
    async def test_async_span(self):
        tracer = Tracer(name="test")
        async with tracer.span("async_op") as s:
            s.set_output("result")
        assert tracer._root_spans[0].output == "result"

    def test_llm_tool_span_filter(self):
        tracer = Tracer(name="test")
        with tracer.span("call1", kind="llm"):
            pass
        with tracer.span("call2", kind="tool"):
            pass
        with tracer.span("call3", kind="llm"):
            pass
        assert len(tracer.llm_spans()) == 2
        assert len(tracer.tool_spans()) == 1


class TestTraceDecorator:
    @pytest.mark.asyncio
    async def test_async_decorator(self):
        tracer = Tracer(name="test")

        @trace(tracer, kind="llm")
        async def my_fn(x: int) -> int:
            return x * 2

        result = await my_fn(5)
        assert result == 10
        assert len(tracer.all_spans) == 1
        assert tracer.all_spans[0].kind == "llm"

    def test_sync_decorator(self):
        tracer = Tracer(name="test")

        @trace(tracer, kind="tool")
        def my_sync_fn(x: int) -> int:
            return x + 1

        result = my_sync_fn(4)
        assert result == 5
        assert tracer.all_spans[0].kind == "tool"
