"""Tests for chat commands and sessions."""
import contextlib
import io
import json
from unittest import mock

import pytest

from superserve import chat, config


def _session(**kw):
    kw.setdefault("system", "sys")
    kw.setdefault("cwd", "/work")
    return chat.ChatSession("model-a", host="http://h", **kw)


def _run(cmd, session):
    buf = io.StringIO()
    with mock.patch.object(chat, "_out", lambda text="": buf.write(str(text) + "\n")):
        chat._handle_slash(cmd, session)
    return buf.getvalue()


def test_clear_keeps_system_prompt_and_starts_new_session():
    s = _session()
    first_id = s.id
    s.history += [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    _run("/clear", s)
    assert s.history == [{"role": "system", "content": "sys"}]
    assert s.id != first_id


def test_clear_saves_the_old_conversation():
    s = _session()
    s.history.append({"role": "user", "content": "remember me"})
    old = s.id
    _run("/clear", s)
    assert config.load_session(old)["title"] == "remember me"


def test_model_shows_current():
    with mock.patch.object(chat, "installed_models", lambda host: ["model-a", "model-b"]):
        out = _run("/model", _session())
    assert "model-a" in out and "model-b" in out


def test_model_switches_and_completes_prefix():
    s = _session()
    with mock.patch.object(chat, "installed_models", lambda host: ["model-a", "model-b:7b"]):
        _run("/model model-b", s)
    assert s.model == "model-b:7b"


def test_model_refuses_unknown():
    s = _session()
    with mock.patch.object(chat, "installed_models", lambda host: ["model-a"]):
        out = _run("/model nope", s)
    assert s.model == "model-a"
    assert "not downloaded" in out


def test_auto_toggles():
    s = _session(confirm=chat.make_confirm(interactive=True))
    _run("/auto", s)
    assert s.auto_approve
    _run("/auto", s)
    assert not s.auto_approve


def test_unknown_command():
    assert "unknown command" in _run("/nope", _session())


def test_exit_raises_system_exit():
    with pytest.raises(SystemExit):
        chat._handle_slash("/exit", _session())


def test_resume_loads_saved_messages():
    old = _session()
    old.history += [{"role": "user", "content": "earlier question"},
                    {"role": "assistant", "content": "earlier answer"}]
    old.save()
    s = _session()
    _run(f"/resume {old.id[:15]}", s)
    assert s.id == old.id
    assert s.history[0] == {"role": "system", "content": "sys"}
    assert s.history[1]["content"] == "earlier question"


def test_sessions_lists_saved():
    old = _session()
    old.history.append({"role": "user", "content": "find the bug"})
    old.save()
    buf = io.StringIO()
    from rich.console import Console
    with mock.patch("superserve.ui.console", Console(file=buf, width=200)):
        chat._handle_slash("/sessions", _session())
    assert "find the bug" in buf.getvalue()


# ---- pasting code instead of editing ----

def _paste_stream(text):
    body = f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\ndata: [DONE]\n\n"
    return io.BytesIO(body.encode())


PASTED = "Here is the updated styles.css:\n```css\nbody {\n  margin: 0;\n}\n.btn { transition: 1s; }\n```"


def test_pasted_code_for_an_existing_file_gets_one_reminder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "styles.css").write_text("body {}\n")
    edit = ('{"name": "write", "arguments": {"path": "styles.css", '
            '"content": "body { margin: 0; }\\n"}}')
    replies = [_paste_stream(PASTED), _paste_stream(edit), _paste_stream("Added the animations.")]
    history = [{"role": "user", "content": "let's add some animations to it"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True,
                                nudge_edits=True)
    assert reply == "Added the animations."
    assert (tmp_path / "styles.css").read_text() == "body { margin: 0; }\n"
    reminders = [m for m in history if str(m.get("content", "")).startswith(chat.AUTO_PREFIX)]
    assert len(reminders) == 1 and "styles.css" in reminders[0]["content"]


@pytest.mark.parametrize("asked", ["show me the css for styles.css", "how would I animate it?",
                                   "explain styles.css"])
def test_no_reminder_when_the_user_asked_to_see_code(tmp_path, monkeypatch, asked):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "styles.css").write_text("body {}\n")
    history = [{"role": "user", "content": asked}]
    assert chat._pasted_instead_of_editing(PASTED, history) is None


def test_no_reminder_without_a_real_file_or_a_real_code_block(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    history = [{"role": "user", "content": "add animations"}]
    assert chat._pasted_instead_of_editing(PASTED, history) is None  # no styles.css here
    (tmp_path / "styles.css").write_text("body {}\n")
    assert chat._pasted_instead_of_editing("Use `styles.css`:\n```\none\n```", history) is None
    assert chat._pasted_instead_of_editing(PASTED, history) == "styles.css"


def test_no_reminder_unless_asked_for():
    replies = [_paste_stream(PASTED)]
    history = [{"role": "user", "content": "add animations to styles.css"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        assert chat.agent_turn("http://h", "m", history) == PASTED


def test_a_promise_without_a_change_gets_a_reminder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "styles.css").write_text("body {}\n")
    history = [{"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": "write", "arguments": '{"path": "styles.css"}'}}]},
               {"role": "user", "content": "let's add some animations to it"}]
    assert "nothing has been changed" in chat._unfinished_change(
        "Sure, I'll add a simple animation to the buttons.", history)
    assert chat._unfinished_change("Which animation would you like?", history) is None
    assert "nothing has been changed" in chat._unfinished_change(
        "Here's what we'll do:\n1. Add keyframes to styles.css\n2. Apply them", history)
    second = chat._unfinished_change("Sure, I'll add it.", history, second=True)
    assert "edit tool call on styles.css" in second and "body {}" in second
    assert chat._unfinished_change("Done: the buttons now fade in.", history) is None
    history[-1]["content"] = "what animations could I add?"
    assert chat._unfinished_change("I'll list a few options.", history) is None
