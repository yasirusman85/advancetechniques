"""
tank — AI-first Python framework.

Batteries-included, async-first, Pydantic-native.

Quick start:
    from tank import ReActAgent, tool
    from tank.providers import openai

    @tool
    def get_weather(city: str) -> str:
        \"\"\"Get the current weather for a city.\"\"\"
        return f"Sunny, 22°C in {city}"

    provider = openai(api_key="sk-...")
    agent = ReActAgent(provider=provider, tools=[get_weather])

    result = agent.run("What's the weather in Paris?")
    print(result.output)
"""

__version__ = "0.1.0"

# Core types
from tank.types import (
    AgentResult,
    AgentStep,
    ChunkType,
    Document,
    Embedding,
    FinishReason,
    LLMResponse,
    Message,
    Role,
    StreamChunk,
    ToolCall,
    ToolResult,
    ToolSchema,
    Usage,
)

# Agents
from tank.agents.react import ReActAgent

# Tools
from tank.tools import Tool, ToolRegistry, tool

# Providers
from tank.providers.base import BaseLLMProvider

# RAG
from tank.rag import RAGPipeline, TextSplitter, Embedder, Retriever

# Vector DBs
from tank.vectordb import (
    BaseVectorDB,
    InMemoryVectorDB,
    QdrantAdapter,
    PineconeAdapter,
)

# Prompts
from tank.prompts import Prompt, PromptRegistry, PromptDiff

# Observability
from tank.observability import Span, Tracer, TracedProvider, trace

# Utils
from tank.utils import stream_to_text, run_sync, retry


__all__ = [
    # Version
    "__version__",
    # Types
    "AgentResult",
    "AgentStep",
    "ChunkType",
    "Document",
    "Embedding",
    "FinishReason",
    "LLMResponse",
    "Message",
    "Role",
    "StreamChunk",
    "ToolCall",
    "ToolResult",
    "ToolSchema",
    "Usage",
    # Agents
    "ReActAgent",
    # Tools
    "Tool",
    "ToolRegistry",
    "tool",
    # Providers
    "BaseLLMProvider",
    # RAG
    "RAGPipeline",
    "TextSplitter",
    "Embedder",
    "Retriever",
    # Vector DBs
    "BaseVectorDB",
    "InMemoryVectorDB",
    "QdrantAdapter",
    "PineconeAdapter",
    # Prompts
    "Prompt",
    "PromptRegistry",
    "PromptDiff",
    # Observability
    "Span",
    "Tracer",
    "TracedProvider",
    "trace",
    # Utils
    "stream_to_text",
    "run_sync",
    "retry",
]
