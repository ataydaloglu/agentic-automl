"""Backend-neutral message and reply types.

Messages use the OpenAI-style chat format that both Ollama and the Qwen chat
template understand:
  {"role": "system" | "user" | "assistant" | "tool", "content": str, "tool_calls"?: [...]}
Tools use {"type": "function", "function": {"name", "description", "parameters"}}.
"""
from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]
ToolSpec = dict[str, Any]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMReply:
    content: str                                   # text without tool-call markup and <think> blocks
    tool_calls: list[ToolCall] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)  # malformed tool calls, fed back to the agent
    raw: str = ""


def assistant_message(reply: LLMReply) -> Message:
    """The assistant turn to append to the history after a reply."""
    msg: Message = {"role": "assistant", "content": reply.content}
    if reply.tool_calls:
        msg["tool_calls"] = [{"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                             for c in reply.tool_calls]
    return msg


def tool_message(name: str, content: str) -> Message:
    """A tool result turn."""
    return {"role": "tool", "name": name, "content": content}
