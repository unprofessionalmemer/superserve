"""Tests for streaming the agent's answers."""
import io
import json
from unittest import mock

from superserve import chat


def _sse(*events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return io.BytesIO(body.encode())


def _text_chunks(*frags):
    return _sse(*({"choices": [{"delta": {"content": f}}]} for f in frags))


def _stream(frags):
    """Run _stream_chat over text fragments; return (response, shown_text)."""
    shown = []
    with mock.patch.object(chat, "_open", lambda url, payload: _text_chunks(*frags)):
        resp = chat._stream_chat("http://h", {}, shown.append)
    return resp, "".join(shown)


# ---- _tool_call_start ----

def test_tool_call_start_states():
    s = chat._tool_call_start
    assert s("{") == "maybe"
    assert s('{"na') == "maybe"
    assert s('{"name"') == "likely"
    assert s('{ \n "arguments"') == "likely"
    assert s("```") == "maybe"
    assert s("```js") == "maybe"
    assert s('```json\n{"name"') == "likely"
    assert s("```python") == "no"
    assert s("{x") == "no"
    assert s('{"foo"') == "no"
    assert s("`ls") == "no"


# ---- _stream_chat ----

def test_plain_text_streams_in_pieces():
    shown = []
    def emit(t):
        shown.append(t)
    with mock.patch.object(chat, "_open", lambda u, p: _text_chunks("Hel", "lo ", "there")):
        resp = chat._stream_chat("http://h", {}, emit)
    assert shown == ["Hel", "lo ", "there"]  # shown as it arrived, not at the end
    assert resp["choices"][0]["message"]["content"] == "Hello there"
    assert resp["_calls"] == []


def test_inline_tool_call_json_is_never_shown():
    resp, shown = _stream(['{"na', 'me": "bash", "argu', 'ments": {"command": "ls"}}'])
    assert shown == ""
    assert resp["_calls"][0][0] == "bash"
    assert resp["_calls"][0][1] == {"command": "ls"}


def test_fenced_inline_tool_call_is_hidden():
    resp, shown = _stream(["```json\n", '{"name": "ls", "arguments": {}}', "\n```"])
    assert shown == ""
    assert resp["_calls"][0][0] == "ls"


def test_prose_before_inline_call_is_shown():
    resp, shown = _stream(["Let me look. ", '{"name": "ls", "arguments": {"path": "."}}'])
    assert shown == "Let me look. "
    assert resp["_calls"][0][0] == "ls"


def test_code_with_braces_is_shown():
    text = "Here:\n```python\ndef f():\n    return {'a': 1}\n```\nDone."
    resp, shown = _stream([text[i:i + 5] for i in range(0, len(text), 5)])
    assert shown == text
    assert resp["_calls"] == []


def test_json_that_is_not_a_tool_call_is_shown():
    text = '{"name": "Ada", "age": 36}'
    resp, shown = _stream([text])
    assert shown == text
    assert resp["_calls"] == []


def test_structured_tool_call_deltas_are_reassembled():
    events = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "t1", "function": {"name": "bash", "arguments": '{"comm'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": 'and": "pwd"}'}}]}}]},
    ]
    with mock.patch.object(chat, "_open", lambda u, p: _sse(*events)):
        resp = chat._stream_chat("http://h", {}, None)
    assert resp["_calls"] == [("bash", {"command": "pwd"}, "t1")]


# ---- rendering ----

def test_renderer_prefixes_each_text_block_once():
    buf = io.StringIO()
    r = chat._Renderer(prefix="AI › ", stream=buf)
    r.text("line one\nline ")
    r.text("two")
    r.line("  ⚙ ls {}")
    r.text("after")
    r.end()
    assert buf.getvalue() == "AI › line one\nline two\n  ⚙ ls {}\nAI › after\n"


def test_agent_turn_streams_final_answer():
    buf = io.StringIO()
    out = chat._Renderer(stream=buf)
    history = [{"role": "user", "content": "hi"}]
    with mock.patch.object(chat, "_open", lambda u, p: _text_chunks("Hi ", "there!")):
        reply = chat.agent_turn("http://h", "m", history, out=out)
    assert reply == "Hi there!"
    assert buf.getvalue() == "Hi there!"
    assert history[-1] == {"role": "assistant", "content": "Hi there!"}


def test_status_line_appears_while_waiting_and_clears():
    import time
    buf = io.StringIO()
    r = chat._Renderer(stream=buf, status=True)
    r.DELAY = 0.1
    r.wait("thinking")
    time.sleep(0.6)
    r.text("hi")
    r.end()
    out = buf.getvalue()
    assert "⋯ thinking" in out
    assert out.endswith("\r\033[Khi\n")  # status erased before the text


def test_no_status_line_when_not_a_terminal():
    import time
    buf = io.StringIO()
    r = chat._Renderer(stream=buf)  # StringIO is not a tty
    r.DELAY = 0.0
    r.wait("thinking")
    time.sleep(0.4)
    r.end()
    assert buf.getvalue() == ""


def test_held_tool_call_triggers_on_hold():
    held = []
    events = _text_chunks('{"name": "ls", ', '"arguments": {}}')
    with mock.patch.object(chat, "_open", lambda u, p: events):
        chat._stream_chat("http://h", {}, lambda t: None, lambda: held.append(1))
    assert held == [1]
