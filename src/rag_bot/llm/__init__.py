"""Model and embedding provider adapters."""

from rag_bot.llm.contracts import GroundedAnswer, GroundedLLMClient
from rag_bot.llm.openai_http import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingClient,
    OpenAIGroundedLLMClient,
)

__all__ = [
    "DEFAULT_CHAT_MODEL",
    "DEFAULT_EMBEDDING_MODEL",
    "GroundedAnswer",
    "GroundedLLMClient",
    "OpenAIEmbeddingClient",
    "OpenAIGroundedLLMClient",
]
