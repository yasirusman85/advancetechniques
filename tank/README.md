# tank 🤖

**AI-first Python framework.** Batteries included, async-first, Pydantic-native.

> Simpler than LangChain. Faster than LlamaIndex. Typed all the way down.

---

## Why tank?

| Feature | tank | LangChain | LlamaIndex |
|---|---|---|---|
| Clean, minimal API | ✅ | ❌ (verbose) | 🟡 |
| Async-first | ✅ | 🟡 | 🟡 |
| Streaming everywhere | ✅ | 🟡 | 🟡 |
| Pydantic v2 native | ✅ | 🟡 | 🟡 |
| Prompt versioning | ✅ | ❌ | ❌ |
| Built-in observability | ✅ | 🟡 (LangSmith) | ❌ |
| Zero magic / no hidden chains | ✅ | ❌ | 🟡 |

---

## Installation

```bash
# Core (no LLM deps)
pip install tank

# With OpenAI
pip install "tank[openai]"

# With Anthropic
pip install "tank[anthropic]"

# With Qdrant vector DB
pip install "tank[qdrant]"

# Everything
pip install "tank[all]"
```

---

## Quick Start

### 1. Simple chat

```python
import asyncio
from tank import Message
from tank.providers.openai import OpenAIProvider

async def main():
    provider = OpenAIProvider()  # reads OPENAI_API_KEY from env

    response = await provider.acomplete([
        Message.system("You are a helpful assistant."),
        Message.user("What is the capital of France?"),
    ])

    print(response.message.content)  # "Paris"
    print(response.usage.total_tokens)
    print(f"{response.latency_ms:.0f}ms")

asyncio.run(main())
```

### 2. Streaming

```python
from tank import stream_to_text

stream = await provider.astream([Message.user("Tell me a joke.")])
text = await stream_to_text(stream, print_live=True)  # streams to terminal
```

### 3. ReAct Agent with tools

```python
from tank import ReActAgent, tool
from tank.providers.openai import OpenAIProvider

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city.
    :param city: City name.
    """
    return f"22°C, Sunny in {city}"

@tool
async def search_web(query: str) -> str:
    """Search the web asynchronously.
    :param query: Search query.
    """
    # Async tools work natively
    return f"Results for: {query}"

agent = ReActAgent(
    provider=OpenAIProvider(),
    tools=[get_weather, search_web],
    max_steps=10,
)

# Sync
result = agent.run("What's the weather in Paris and Tokyo?")
print(result.output)

# Async
result = await agent.arun("What's the weather in Paris?")

# Streaming
async for chunk in agent.astream("What's the weather?"):
    print(chunk.text, end="", flush=True)
```

### 4. RAG Pipeline

```python
from tank import RAGPipeline, InMemoryVectorDB
from tank.providers.openai import OpenAIProvider

pipeline = RAGPipeline(
    provider=OpenAIProvider(),
    vector_db=InMemoryVectorDB(),
    chunk_size=512,
    top_k=5,
)

# Ingest documents
await pipeline.aingest([
    "Python was created by Guido van Rossum...",
    "FastAPI is a modern web framework...",
])

# Query
response = await pipeline.aquery("Who created Python?")
print(response.message.content)

# Streaming query
stream = await pipeline.astream_query("What is FastAPI?")
await stream_to_text(stream, print_live=True)
```

### 5. Prompt Versioning

```python
from tank import Prompt, PromptRegistry

registry = PromptRegistry(persist_path="./prompts.json")

registry.register(Prompt(
    name="summarize",
    version="1.0",
    template="Summarize: {text}",
))

registry.register(Prompt(
    name="summarize",
    version="2.0",
    template="Summarize in {style} style for {audience}:\n\n{text}",
    tags=["enhanced"],
))

# Always get latest
prompt = registry.get("summarize")

# Render
text = registry.render("summarize",
    style="bullet points",
    audience="developers",
    text="Some long document..."
)

# Diff versions
diff = registry.diff("summarize", "1.0", "2.0")
print(diff.show())
```

### 6. Observability

```python
from tank import Tracer, TracedProvider
from tank.providers.openai import OpenAIProvider

tracer = Tracer(name="my_session")
provider = TracedProvider(OpenAIProvider(), tracer=tracer)

# All calls are automatically traced
response = await provider.acomplete([Message.user("Hello")])

tracer.print()   # Pretty print to console
tracer.save("trace.json")  # Export to file

print(f"LLM calls  : {len(tracer.llm_spans())}")
print(f"Total tokens: {tracer.total_tokens}")
```

### 7. Multiple providers

```python
from tank.providers.openai import OpenAIProvider
from tank.providers.anthropic import AnthropicProvider

openai = OpenAIProvider(default_model="gpt-4o")
claude = AnthropicProvider(default_model="claude-3-5-sonnet-20241022")

# Identical interface — swap providers freely
for provider in [openai, claude]:
    resp = await provider.acomplete([Message.user("Hello!")])
    print(f"{provider.name}: {resp.message.content}")
```

### 8. Vector Databases

```python
# In-memory (testing/dev)
from tank import InMemoryVectorDB
db = InMemoryVectorDB()

# Qdrant
from tank import QdrantAdapter
db = QdrantAdapter(url="http://localhost:6333", collection="my_docs")

# Pinecone
from tank import PineconeAdapter
db = PineconeAdapter(api_key="...", index_name="my-index")

# Unified interface — works the same regardless of backend
await db.aadd(documents)
results = await db.asearch(query_vector, top_k=5)
```

---

## Architecture

```
tank/
├── types.py          # All core Pydantic models (Message, Document, etc.)
├── providers/
│   ├── base.py       # Abstract BaseLLMProvider (async-first)
│   ├── openai.py     # OpenAI (GPT-4o, GPT-4, etc.)
│   └── anthropic.py  # Anthropic (Claude 3.x)
├── agents/
│   └── react.py      # ReAct agent with streaming + tool calling
├── tools/
│   └── __init__.py   # @tool decorator, ToolRegistry
├── rag/
│   └── __init__.py   # TextSplitter, Embedder, Retriever, RAGPipeline
├── vectordb/
│   └── __init__.py   # InMemoryVectorDB, QdrantAdapter, PineconeAdapter
├── prompts/
│   └── __init__.py   # Prompt, PromptRegistry, PromptDiff
└── observability/
    └── __init__.py   # Tracer, Span, TracedProvider, @trace
```

---

## Design principles

1. **Async-first, sync available** — every method has an `a` prefix for async and a plain sync wrapper
2. **Streaming is default** — `astream()` is on every provider and agent
3. **Pydantic all the way** — all data is typed, validated, serializable
4. **No magic** — no hidden chains, no invisible state, no monkey-patching
5. **Pluggable** — swap providers, vector DBs, and tools without changing application code
6. **Observable** — every call can be traced and exported

---

## Running Tests

```bash
pip install "tank[dev]"
pytest tests/unit/  # no API keys needed
```

---

## License

MIT
