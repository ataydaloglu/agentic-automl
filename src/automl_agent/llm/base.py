"""Common interface every LLM backend implements, so the agent loop does not care which one runs."""
from typing import Protocol

from automl_agent.llm.types import LLMReply, Message, ToolSpec


class LLMBackend(Protocol):
    name: str

    def chat(self, messages: list[Message], tools: list[ToolSpec] | None = None,
             temperature: float | None = None) -> LLMReply:
        """Send the conversation (and available tools); return text plus parsed tool calls.
        temperature overrides the configured one for this call (used to break repetition)."""
        ...
