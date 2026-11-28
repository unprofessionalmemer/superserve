"""Tests for the SuperServe proxy tool-call rewriting."""
from superserve.proxy import (
    parse_tool_call,
    rebuild_tool_stream,
    looks_like_tool_call,
    rewrite_tool_response,
)


def rewrite(body):
    return rewrite_tool_response(body)


def test_looks_like_tool_call():
    assert looks_like_tool_call('{"name": "bash", "arguments": {"command": "ls"}}')
    assert looks_like_tool_call('{\n  "name": "bash",\n  "arguments": {"command": "pwd"}\n}')
    assert looks_like_tool_call('{"name": "read", "arguments": {"path": "/tmp/x"}}')
    # Not a tool call.
    assert not looks_like_tool_call("Just some regular text.")
    assert not looks_like_tool_call('{"foo": "bar"}')  # no name
    assert not looks_like_tool_call(123)


def test_looks_like_tool_call_handles_markdown_fence():
    fenced = '```json\n{"name": "bash", "arguments": {"command": "echo hi"}}\n```'
    assert looks_like_tool_call(fenced)


def test_looks_like_tool_call_handles_prose_prefix():
    wrapped = 'Here is the tool call:\n{"name": "bash", "arguments": {"command": "pwd"}}'
    assert looks_like_tool_call(wrapped)


def test_parse_tool_call_handles_markdown_fence():
    fenced = '```json\n{"name": "bash", "arguments": {"command": "echo hi"}}\n```'
    name, args = parse_tool_call(fenced)
    assert name == "bash"
    assert '"echo hi"' in args


def test_rewrite_tool_response_nonstream():
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": '{"name": "bash", "arguments": {"command": "ls"}}',
                },
                "finish_reason": "stop",
            }
        ]
    }
    out, changed = rewrite(body)
    assert changed
    msg = out["choices"][0]["message"]
    assert msg["content"] is None
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["tool_calls"][0]["function"]["name"] == "bash"
    assert '"ls"' in msg["tool_calls"][0]["function"]["arguments"]


def test_rewrite_leaves_normal_text_alone():
    body = {
        "choices": [
            {"message": {"role": "assistant", "content": "Hello there"}, "finish_reason": "stop"}
        ]
    }
    out, changed = rewrite(body)
    assert not changed
    assert out["choices"][0]["message"]["content"] == "Hello there"


def test_rewrite_leaves_structured_tool_calls_alone():
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"type": "function", "function": {"name": "read", "arguments": "{}"}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    out, changed = rewrite(body)
    assert not changed


def test_parse_tool_call_arguments_variants():
    name, args = parse_tool_call('{"name": "bash", "parameters": {"command": "x"}}')
    assert name == "bash"
    assert '"x"' in args


def test_rebuild_tool_stream_has_finish_reason():
    chunks = []
    data = rebuild_tool_stream(chunks, "qwen2.5-coder:7b", '{"name": "bash", "arguments": {"command": "pwd"}}')
    sse = data.decode()
    assert "delta" in sse
    assert '"finish_reason": "tool_calls"' in sse
    assert "data: [DONE]" in sse