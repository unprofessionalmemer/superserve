"""Tests for chat commands and sessions."""
import contextlib
import io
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
