"""Extract tool calls from a model reply and handle malformed ones.

Qwen models write tool calls as
    <tool_call>
    {"name": "train_model", "arguments": {...}}
    </tool_call>
This parser removes <think>...</think> blocks, reads every <tool_call> block,
and also accepts a bare JSON object with "name" and "arguments" when the model
forgets the tags. Malformed calls become error strings (fed back to the agent),
never exceptions.
"""
import json
import re

from automl_agent.llm.types import LLMReply, ToolCall

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)


def _to_call(obj: object) -> ToolCall:
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        raise ValueError('a tool call must be a JSON object with a string "name"')
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    if not isinstance(args, dict):
        raise ValueError('"arguments" must be a JSON object')
    return ToolCall(name=obj["name"], arguments=args)


def _bare_json_call(text: str) -> ToolCall | None:
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`").removeprefix("json").strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return _to_call(obj) if isinstance(obj, dict) and "name" in obj and "arguments" in obj else None


def _strip_thinking(text: str) -> str:
    text = THINK_RE.sub("", text)
    # thinking-only models may emit reasoning with only a closing tag (opening tag was in the prompt)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def parse_reply(text: str) -> LLMReply:
    without_think = _strip_thinking(text)
    calls, errors = [], []
    for i, block in enumerate(TOOL_CALL_RE.findall(without_think), start=1):
        try:
            calls.append(_to_call(json.loads(block.strip())))
        except (json.JSONDecodeError, ValueError) as e:
            errors.append(f"tool call {i} is not valid: {e}. Raw: {block.strip()[:300]}")
    content = TOOL_CALL_RE.sub("", without_think).strip()
    if not calls and not errors:
        bare = _bare_json_call(content)
        if bare:
            calls, content = [bare], ""
    return LLMReply(content=content, tool_calls=calls, parse_errors=errors, raw=text)
