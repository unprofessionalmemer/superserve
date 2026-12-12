"""Tests for asking before the agent runs commands or changes files."""
import os
import tempfile
from unittest import mock

from superserve import chat


def _answers(*replies):
    it = iter(replies)
    return lambda prompt="": next(it)


def test_read_only_tools_never_ask():
    confirm = chat.make_confirm(input_fn=_answers(), interactive=True)
    assert confirm("read", {"path": "x"})
    assert confirm("ls", {})


def test_mutating_tool_yes_and_no():
    confirm = chat.make_confirm(input_fn=_answers("y", "n", ""), interactive=True)
    assert confirm("bash", {"command": "ls"}) is True
    assert confirm("write", {"path": "f", "content": "x"}) is False
    assert confirm("edit", {"path": "f", "old_text": "a", "new_text": "b"}) is False  # Enter = no


def test_always_allows_rest_of_session():
    confirm = chat.make_confirm(input_fn=_answers("a"), interactive=True)
    assert confirm("bash", {"command": "ls"})
    assert confirm("bash", {"command": "pwd"})  # would raise StopIteration if it asked


def test_auto_approve_skips_prompt():
    confirm = chat.make_confirm(auto_approve=True, input_fn=_answers(), interactive=True)
    assert confirm("bash", {"command": "ls"})


def test_non_interactive_declines():
    confirm = chat.make_confirm(input_fn=_answers(), interactive=False)
    assert confirm("bash", {"command": "ls"}) is False
    assert confirm("read", {"path": "x"}) is True


def test_auto_slash_toggles():
    confirm = chat.make_confirm(interactive=True)
    chat._handle_slash("/auto", [], "m", confirm)
    assert confirm.state["allow_all"] is True
    chat._handle_slash("/auto", [], "m", confirm)
    assert confirm.state["allow_all"] is False


def _sse(*events):
    """Fake streaming HTTP response made of server-sent events."""
    import io, json
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return io.BytesIO(body.encode())


def _tool_response(name, args_json):
    return _sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "type": "function",
         "function": {"name": name, "arguments": args_json}}]}}]})


def _text_response(text):
    return _sse({"choices": [{"delta": {"content": text}}]})


def test_agent_turn_declined_tool_does_not_run():
    with tempfile.TemporaryDirectory() as d:
        target = os.path.join(d, "should_not_exist.txt")
        responses = iter([
            _tool_response("write", '{"path": "%s", "content": "x"}' % target),
            _text_response("ok, I won't"),
        ])
        history = [{"role": "user", "content": "make a file"}]
        with mock.patch.object(chat, "_open", lambda url, payload: next(responses)):
            reply = chat.agent_turn("http://h", "m", history, confirm=lambda n, a: False)
        assert reply == "ok, I won't"
        assert not os.path.exists(target)
        tool_msgs = [m for m in history if m["role"] == "tool"]
        assert tool_msgs[0]["content"] == chat.DECLINED_MESSAGE


def test_agent_turn_approved_tool_runs():
    with tempfile.TemporaryDirectory() as d:
        target = os.path.join(d, "made.txt")
        responses = iter([
            _tool_response("write", '{"path": "%s", "content": "hi"}' % target),
            _text_response("done"),
        ])
        history = [{"role": "user", "content": "make a file"}]
        with mock.patch.object(chat, "_open", lambda url, payload: next(responses)):
            chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True)
        with open(target) as fh:
            assert fh.read() == "hi"
