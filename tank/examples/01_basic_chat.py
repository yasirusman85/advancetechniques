"""
examples/01_basic_chat.py — Simple LLM chat with streaming
"""

import asyncio
from tank import Message, stream_to_text
from tank.providers.openai import OpenAIProvider


async def main():
    provider = OpenAIProvider()  # uses OPENAI_API_KEY from env

    # --- Non-streaming ---
    response = await provider.acomplete(
        messages=[
            Message.system("You are a helpful assistant."),
            Message.user("What is the capital of France?"),
        ]
    )
    print("Answer:", response.message.content)
    print("Tokens:", response.usage.total_tokens)
    print("Latency:", f"{response.latency_ms:.0f}ms")

    # --- Streaming ---
    print("\nStreaming: ", end="")
    stream = await provider.astream(
        messages=[Message.user("Tell me a short joke.")],
        temperature=0.9,
    )
    text = await stream_to_text(stream, print_live=True)


if __name__ == "__main__":
    asyncio.run(main())
