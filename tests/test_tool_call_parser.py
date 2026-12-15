"""Tests for parsing LLM tool calls."""
from automl_agent.llm.tool_call_parser import parse_reply


def test_qwen_tagged_call():
    r = parse_reply('Trying RF.\n<tool_call>\n{"name": "train_model", "arguments": {"model": "random_forest"}}\n</tool_call>')
    assert r.content == "Trying RF."
    assert r.tool_calls[0].name == "train_model"
    assert r.tool_calls[0].arguments == {"model": "random_forest"}
    assert not r.parse_errors


def test_think_block_removed_and_multiple_calls():
    text = ('<think>hmm</think><tool_call>{"name": "a", "arguments": {}}</tool_call>'
            '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>')
    r = parse_reply(text)
    assert [c.name for c in r.tool_calls] == ["a", "b"]
    assert r.content == ""


def test_reasoning_with_only_closing_think_tag():
    r = parse_reply('Let me think about it...\n</think>\n<tool_call>{"name": "a", "arguments": {}}</tool_call>')
    assert r.tool_calls[0].name == "a" and r.content == ""


def test_malformed_call_becomes_error():
    r = parse_reply('<tool_call>{"name": "train_model", "arguments": {model: rf}}</tool_call>')
    assert not r.tool_calls
    assert len(r.parse_errors) == 1


def test_missing_closing_tag():
    r = parse_reply('<tool_call>{"name": "finish", "arguments": {}}')
    assert r.tool_calls[0].name == "finish"


def test_bare_json_and_string_arguments():
    r = parse_reply('```json\n{"name": "list_models", "arguments": "{\\"task\\": \\"regression\\"}"}\n```')
    assert r.tool_calls[0].arguments == {"task": "regression"}


def test_plain_text_has_no_calls():
    r = parse_reply("I am done.")
    assert r.content == "I am done." and not r.tool_calls and not r.parse_errors
