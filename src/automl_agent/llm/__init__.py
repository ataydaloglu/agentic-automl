"""Talking to the local LLM. Two interchangeable backends: Ollama and Hugging Face transformers."""
from automl_agent.llm.base import LLMBackend
from automl_agent.llm.factory import make_backend
from automl_agent.llm.settings import LLMSettings, load_llm_settings
from automl_agent.llm.types import LLMReply, ToolCall, assistant_message, tool_message

__all__ = ["LLMBackend", "LLMReply", "LLMSettings", "ToolCall", "assistant_message",
           "load_llm_settings", "make_backend", "tool_message"]
