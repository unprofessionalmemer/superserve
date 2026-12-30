"""Tests for streaming the agent's answers."""
import io
import json
from unittest import mock
import pytest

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


# ---- thinking models ----

def _reason_stream(*deltas):
    body = "".join(f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n" for d in deltas)
    return io.BytesIO((body + "data: [DONE]\n\n").encode())


def _collect(*deltas):
    reason, text = [], []
    with mock.patch.object(chat, "_open", lambda u, p: _reason_stream(*deltas)):
        resp = chat._stream_chat("http://h", {}, on_text=text.append, on_reason=reason.append)
    return "".join(reason), "".join(text), resp["choices"][0]["message"]["content"]


def test_reasoning_field_goes_to_on_reason_not_the_answer():
    reason, text, content = _collect({"reasoning": "hmm, "}, {"reasoning_content": "ok"},
                                     {"content": "Answer."})
    assert reason == "hmm, ok" and text == "Answer." and content == "Answer."


@pytest.mark.parametrize("chunks", [
    ["<think>plan it</think>\n\nAnswer."],
    ["<th", "ink>plan", " it</th", "ink>", "\n\nAns", "wer."],
    ["  <think>", "plan it", "</think>Answer."],
])
def test_think_tags_are_split_off_however_they_arrive(chunks):
    reason, text, content = _collect(*({"content": c} for c in chunks))
    assert reason.strip() == "plan it"
    assert text.strip() == "Answer." and content.strip() == "Answer."


def test_text_that_merely_mentions_think_is_untouched():
    reason, text, content = _collect({"content": "<thi"}, {"content": "s is fine>"})
    assert reason == "" and content == "<this is fine>"
    reason, text, content = _collect({"content": "Use <think> tags"})
    assert content == "Use <think> tags"


def test_unfinished_thinking_stays_out_of_the_answer():
    reason, text, content = _collect({"content": "<think>still going"})
    assert reason == "still going" and not content


def test_tool_calls_still_work_after_thinking():
    reason, text, content = _collect(
        {"content": "<think>read it</think>"},
        {"content": '{"name": "read", "arguments": {"path": "a.py"}}'})
    with mock.patch.object(chat, "_open", lambda u, p: _reason_stream(
            {"content": "<think>read it</think>"},
            {"content": '{"name": "read", "arguments": {"path": "a.py"}}'})):
        resp = chat._stream_chat("http://h", {}, on_text=lambda t: None)
    assert resp["_calls"][0][0] == "read" and reason == "read it"


# ---- the connection breaking, and errors in the stream ----

import http.client  # noqa: E402


class _Dies:
    def __init__(self, error):
        self.error = error

    def __enter__(self): return self
    def __exit__(self, *a): return False

    def __iter__(self):
        yield f'data: {json.dumps({"choices": [{"delta": {"content": "Hi "}}]})}\n'.encode()
        raise self.error


@pytest.mark.parametrize("error, says", [
    (ConnectionResetError(104, "Connection reset by peer"), "lost the connection"),
    (http.client.IncompleteRead(b""), "lost the connection"),
    (TimeoutError("timed out"), "stopped answering"),
])
def test_a_broken_connection_is_a_clear_error(error, says):
    with mock.patch.object(chat, "_open", lambda url, payload: _Dies(error)):
        with pytest.raises(RuntimeError, match=says):
            chat._stream_chat("http://h", {}, lambda t: None)


def test_a_broken_connection_while_stopping_is_just_a_stop():
    cancel = chat.Cancel()
    cancel.trigger()
    cancel.check = lambda: None  # stopping, but the reader hasn't noticed yet
    with mock.patch.object(chat, "_open", lambda url, payload: _Dies(ConnectionResetError())):
        with pytest.raises(KeyboardInterrupt):
            chat._stream_chat("http://h", {}, lambda t: None, cancel=cancel)


def test_opening_a_dropped_connection_is_a_clear_error():
    def refuse(req, timeout=None):
        raise http.client.RemoteDisconnected("Remote end closed connection")
    with mock.patch.object(chat.urllib.request, "urlopen", refuse):
        with pytest.raises(RuntimeError, match="lost the connection"):
            chat._open("http://h/v1/chat/completions", {})


def test_an_error_in_the_stream_is_reported():
    events = _sse({"choices": [{"delta": {"content": ""}}]},
                  {"error": {"message": "model runner has unexpectedly stopped"}})
    with mock.patch.object(chat, "_open", lambda url, payload: events):
        with pytest.raises(RuntimeError, match="reported an error: model runner has"):
            chat._stream_chat("http://h", {}, lambda t: None)


def test_a_reply_cut_off_by_a_full_window_is_kept():
    events = _sse({"choices": [{"delta": {"content": "Part one..."}}]},
                  {"choices": [{"delta": {}, "finish_reason": "length"}]})
    history = [{"role": "user", "content": "write an essay"}]
    with mock.patch.object(chat, "_open", lambda url, payload: events):
        assert chat.agent_turn("http://h", "m", history) == "Part one..."
    assert history[-1] == {"role": "assistant", "content": "Part one..."}


def test_inline_chat_goes_on_after_a_broken_connection(monkeypatch, capsys):
    from superserve import ui
    lines = iter(["hi", "again"])

    class Prompt:
        def prompt(self, message):
            try:
                return next(lines)
            except StopIteration:
                raise EOFError
    monkeypatch.setattr(ui, "make_prompt", lambda path, toolbar, add_images=None: Prompt())
    monkeypatch.setattr(chat, "model_runtime", lambda host, model: None)
    replies = [_Dies(ConnectionResetError(104, "reset")), _text_chunks("Back.")]
    with mock.patch.object(chat, "_open", lambda url, payload: replies.pop(0)):
        chat.chat_loop("m", host="http://h")
    out = capsys.readouterr().out
    assert "lost the connection" in out and "Back." in out


def test_only_the_first_wait_of_a_cold_model_is_spinning_up(monkeypatch):
    monkeypatch.setattr(chat, "_cold", lambda host, model: True)
    waits = []

    class Out:
        def wait(self, label="thinking"): waits.append(label)
        def text(self, frag): pass
        def line(self, *a, **k): pass
        def tool_call(self, *a): pass
        def tool_result(self, *a): pass
    replies = [_sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {
        "name": "ls", "arguments": "{}"}}]}}]}), _text_chunks("Done.")]
    with mock.patch.object(chat, "_open", lambda url, payload: replies.pop(0)):
        chat.agent_turn("http://h", "m", [{"role": "user", "content": "list"}], out=Out())
    assert waits[0] == chat.SPINNING_UP and waits[-1] == "thinking"
    assert waits.count(chat.SPINNING_UP) == 1


def test_cold_means_a_local_model_that_isnt_loaded(monkeypatch):
    from importlib import reload
    fresh = reload(chat)
    try:
        with mock.patch.object(fresh, "model_runtime", lambda host, model: None):
            assert fresh._cold("http://127.0.0.1:11434", "ornith:9b")
            assert not fresh._cold("http://127.0.0.1:11434", "openai/gpt-5")
            assert not fresh._cold("http://other:11434", "ornith:9b")
        with mock.patch.object(fresh, "model_runtime", lambda host, model: {"size": 1}):
            assert not fresh._cold("http://127.0.0.1:11434", "ornith:9b")
    finally:
        reload(chat)
