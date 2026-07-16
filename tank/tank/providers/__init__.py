"""tank.providers — LLM provider adapters."""

from tank.providers.base import BaseLLMProvider

__all__ = ["BaseLLMProvider"]

# Lazy imports — avoid hard dependency errors at import time


def openai(**kwargs):  # type: ignore
    from tank.providers.openai import OpenAIProvider
    return OpenAIProvider(**kwargs)


def anthropic(**kwargs):  # type: ignore
    from tank.providers.anthropic import AnthropicProvider
    return AnthropicProvider(**kwargs)
