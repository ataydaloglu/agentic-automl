"""LLM backend for a model served by local Ollama (default qwen3:4b, tools on).

With think: true Ollama returns the reasoning separately from the answer; it is
kept in `raw` for the logs and stripped before parsing.

Ollama parses tool calls itself; if a reply has none, the text is run through
the shared parser in case the model wrote the call as plain text.
"""
import json

from automl_agent.llm.settings import LLMSettings
from automl_agent.llm.tool_call_parser import parse_reply
from automl_agent.llm.types import LLMReply, Message, ToolCall, ToolSpec


class OllamaBackend:
    name = "ollama"

    def __init__(self, settings: LLMSettings):
        import ollama  # imported here so the transformers backend works without it

        self.settings = settings
        self.model = settings.ollama.model
        self.client = ollama.Client(host=settings.ollama.host)

    def chat(self, messages: list[Message], tools: list[ToolSpec] | None = None,
             temperature: float | None = None) -> LLMReply:
        temp = self.settings.temperature if temperature is None else temperature
        response = self.client.chat(
            model=self.model,
            messages=messages,
            tools=tools or None,
            think=self.settings.think,
            options={"temperature": temp, "num_predict": self.settings.max_new_tokens,
                     "num_ctx": self.settings.ollama.num_ctx,
                     **({"seed": self.settings.seed} if self.settings.seed is not None else {})},
        )
        msg = response.message
        text = msg.content or ""
        thinking = getattr(msg, "thinking", None) or ""
        raw = f"<think>{thinking}</think>{text}" if thinking else text  # keep reasoning in the log
        if not msg.tool_calls:
            reply = parse_reply(raw)
            if response.done_reason == "length" and not reply.tool_calls:
                reply.parse_errors.append("reply was cut off at the token limit before a tool call")
            return reply
        calls, errors = [], []
        for c in msg.tool_calls:
            args = c.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError as e:
                    errors.append(f"arguments for {c.function.name} are not valid JSON: {e}")
                    continue
            calls.append(ToolCall(name=c.function.name, arguments=dict(args)))
        reply = parse_reply(text)
        return LLMReply(content=reply.content, tool_calls=calls, parse_errors=errors, raw=raw)
