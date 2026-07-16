"""
examples/05_observability.py — Tracing LLM calls and agent runs

Set OPENAI_API_KEY before running:
    export OPENAI_API_KEY=sk-...
    python3 examples/05_observability.py
"""

import asyncio
from tank import Tracer, TracedProvider, ReActAgent, tool
from tank.providers.openai import OpenAIProvider


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    :param expression: A Python math expression e.g. '2 ** 10' or '1024 / 4'.
    """
    import ast
    import operator

    _ops = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg,
    }

    def _eval(node: ast.expr) -> float:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ops:
            return _ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ops:
            return _ops[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported: {ast.dump(node)}")

    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as exc:
        return f"Error: {exc}"


async def main():
    base_provider = OpenAIProvider()
    tracer = Tracer(name="traced_agent_session", verbose=True)

    # Wrap provider — all LLM calls are automatically traced
    provider = TracedProvider(base_provider, tracer=tracer)

    agent = ReActAgent(
        provider=provider,
        tools=[calculate],
        max_steps=5,
    )

    async with tracer.span("agent_run", kind="agent") as span:
        span.set_input({"query": "What is 2 to the power of 16?"})
        result = await agent.arun("What is 2 to the power of 16?")
        span.set_output(result.output)
        span.set_meta(steps=len(result.steps), success=result.success)

    # Pretty-print the full trace
    tracer.print()

    # Export to file for inspection
    tracer.save("trace_output.json")
    print("Trace saved to trace_output.json")

    print(f"LLM calls   : {len(tracer.llm_spans())}")
    print(f"Tool calls  : {len(tracer.tool_spans())}")
    print(f"Total tokens: {tracer.total_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
