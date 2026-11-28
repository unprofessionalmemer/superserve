"""Tests for the standalone chat module."""
import contextlib
import io

from superserve.chat import _handle_slash


def test_clear_keeps_system_prompt():
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    result = _handle_slash("/clear", history, "model")
    assert result is True
    assert history == [{"role": "system", "content": "sys"}]


def test_clear_without_system_empties():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    _handle_slash("/clear", history, "model")
    assert history == []


def test_model_prints():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _handle_slash("/model", [], "qwen2.5-coder:14b")
    assert "qwen2.5-coder:14b" in buf.getvalue()


def test_unknown_command():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = _handle_slash("/nope", [], "model")
    assert result is True
    assert "unknown command" in buf.getvalue()


def test_exit_raises_system_exit():
    try:
        _handle_slash("/exit", [], "model")
        assert False, "should have exited"
    except SystemExit:
        pass