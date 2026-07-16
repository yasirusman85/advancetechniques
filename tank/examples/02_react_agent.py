"""
examples/02_react_agent.py — ReAct agent with tool calling

Set OPENAI_API_KEY before running:
    export OPENAI_API_KEY=sk-...
    python3 examples/02_react_agent.py
"""

import asyncio
import ast
import operator
from tank import ReActAgent, tool
from tank.providers.openai import OpenAIProvider


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    :param expression: A Python math expression e.g. '2 + 2' or '100 * 1.15'.
    """
    _ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def _eval(node: ast.expr) -> float:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ops:
            return _ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ops:
            return _ops[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported operation: {ast.dump(node)}")

    try:
        result = _eval(ast.parse(expression, mode="eval").body)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Return the current date and time.

    :param timezone: Timezone name e.g. 'UTC', 'US/Eastern'. Defaults to UTC.
    """
    from datetime import datetime, timezone as tz
    import zoneinfo

    try:
        zone = zoneinfo.ZoneInfo(timezone)
        now = datetime.now(zone)
    except Exception:
        now = datetime.now(tz.utc)
    return now.strftime("%Y-%m-%d %H:%M:%S %Z")


@tool
def count_words(text: str) -> str:
    """Count the number of words in a text.

    :param text: The text to count words in.
    """
    words = len(text.split())
    chars = len(text)
    return f"{words} words, {chars} characters"


async def main():
    provider = OpenAIProvider()  # reads OPENAI_API_KEY from env

    agent = ReActAgent(
        provider=provider,
        tools=[calculate, get_current_time, count_words],
        system_prompt="You are a helpful assistant. Use tools to answer questions accurately.",
        max_steps=5,
        verbose=True,
    )

    print("=== Non-streaming agent run ===")
    result = await agent.arun(
        "What is 15% tip on $87.50? Also what time is it in UTC right now?"
    )
    print("\nFinal answer:", result.output)
    print(f"Steps taken : {len(result.steps)}")
    print(f"Total tokens: {result.usage.total_tokens if result.usage else 'N/A'}")

    print("\n\n=== Streaming agent run ===")
    async for chunk in agent.astream("How many words are in: 'The quick brown fox jumps over the lazy dog'?"):
        if chunk.text:
            print(chunk.text, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
