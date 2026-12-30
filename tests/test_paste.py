"""Tests for pasting images: Ctrl+V, pasted image files, empty pastes."""
import struct
import zlib
from unittest import mock

import pytest
from textual import events

from superserve import references, tui
from test_tui import _run, _until


def png(w=3, h=2):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.fixture
def pics(tmp_path):
    (tmp_path / "my pics").mkdir()
    a = tmp_path / "shot.png"
    b = tmp_path / "my pics" / "diagram one.png"
    a.write_bytes(png())
    b.write_bytes(png(4, 4))
    (tmp_path / "notes.txt").write_text("hi")
    return a, b, tmp_path


# ---- what counts as pasted image files ----

def test_pasted_paths_that_are_images(pics):
    a, b, tmp = pics
    assert references.image_paths(str(a)) == [str(a)]
    assert references.image_paths(f"'{b}'") == [str(b)]                 # dragged in, quoted
    assert references.image_paths(str(b)) == [str(b)]                   # spaces, one per line
    assert references.image_paths(f"file://{str(b).replace(' ', '%20')}\n") == [str(b)]
    assert references.image_paths(f"{a}\n{b}") == [str(a), str(b)]      # several files
    assert references.image_paths(f"'{a}' '{b}'") == [str(a), str(b)]


def test_pasted_text_stays_text(pics):
    a, _b, tmp = pics
    for text in ["shot.png", "look at this", f"{a} is broken", str(tmp / "notes.txt"),
                 str(tmp / "missing.png"), f"{a}\n{tmp / 'notes.txt'}", ""]:
        assert references.image_paths(text) is None, text


def test_clipboard_text_asks_for_text_only(monkeypatch):
    monkeypatch.setattr(references.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(references.shutil, "which", lambda name: "/usr/bin/" + name)
    asked = []

    def run(cmd, timeout=10):
        asked.append(cmd)
        return 0, b"hello", ""
    with mock.patch.object(references, "_run", run):
        assert references.clipboard_text() == "hello"
    assert asked == [["wl-paste", "--no-newline", "--type", "text"]]
    monkeypatch.delenv("WAYLAND_DISPLAY")
    monkeypatch.delenv("DISPLAY", raising=False)
    assert references.clipboard_text() == ""


# ---- the full-screen chat ----

def _image_on_clipboard(monkeypatch, data=None):
    monkeypatch.setattr(references, "grab_clipboard",
                        lambda: (data or png(), "image/png", "clipboard"))


def _no_image(monkeypatch, text=""):
    def none():
        raise references.RefError("there's no image on the clipboard")
    monkeypatch.setattr(references, "grab_clipboard", none)
    monkeypatch.setattr(references, "clipboard_text", lambda: text)


def test_ctrl_v_pastes_an_image_as_a_reference(monkeypatch):
    _image_on_clipboard(monkeypatch)

    async def t(pilot, app):
        await pilot.press("ctrl+v")
        await _until(pilot, lambda: len(app.session.references) == 1)
        assert app.input.text == "" and "clipboard, PNG 3×2" in str(app.query_one("#refs").content)
    _run([], t)


def test_ctrl_v_pastes_text_when_theres_no_image(monkeypatch):
    _no_image(monkeypatch, text="some text")

    async def t(pilot, app):
        await pilot.press("ctrl+v")
        await _until(pilot, lambda: app.input.text == "some text")
        assert app.session.references == []
    _run([], t)


def test_ctrl_v_with_nothing_says_why(monkeypatch):
    _no_image(monkeypatch)
    notes = []

    async def t(pilot, app):
        monkeypatch.setattr(app, "notify", lambda msg, **k: notes.append(msg))
        await pilot.press("ctrl+v")
        await _until(pilot, lambda: notes)
        assert "no image on the clipboard" in notes[0]
    _run([], t)


def test_pasted_image_files_become_references(monkeypatch, pics):
    a, b, _ = pics

    async def t(pilot, app):
        app.input.post_message(events.Paste(f"{a}\n{b}"))
        await _until(pilot, lambda: len(app.session.references) == 2)
        assert app.input.text == ""
    _run([], t)


def test_pasted_text_is_text(monkeypatch, pics):
    a, _, _ = pics

    async def t(pilot, app):
        app.input.post_message(events.Paste(f"why does {a} look wrong?"))
        await _until(pilot, lambda: "look wrong" in app.input.text)
        assert app.session.references == []
    _run([], t)


def test_an_empty_paste_looks_for_an_image(monkeypatch):
    _image_on_clipboard(monkeypatch)

    async def t(pilot, app):
        app.input.post_message(events.Paste(""))
        await _until(pilot, lambda: len(app.session.references) == 1)
    _run([], t)


# ---- the inline chat ----

def _bindings(add_images):
    from prompt_toolkit.keys import Keys
    from superserve import ui
    import tempfile
    session = ui.make_prompt(tempfile.mktemp(), lambda: "", add_images)
    kb = session.key_bindings

    def handler(key):
        return kb.get_bindings_for_keys((key,))[-1].handler
    return handler(Keys.ControlV), handler(Keys.BracketedPaste)


class _Event:
    def __init__(self, data=""):
        from prompt_toolkit.buffer import Buffer
        self.data, self.current_buffer = data, Buffer()


def test_inline_ctrl_v_and_pastes(monkeypatch, pics):
    from superserve import ui
    a, _, _ = pics
    asked = []

    def add_images(paths):
        asked.append(paths)
        return paths is not None or bool(image), ["added"]
    monkeypatch.setattr(ui, "console", mock.Mock())
    monkeypatch.setattr("prompt_toolkit.application.run_in_terminal", lambda fn: fn())
    ctrl_v, paste = _bindings(add_images)

    image = True
    e = _Event()
    ctrl_v(e)
    assert asked == [None] and e.current_buffer.text == ""

    image = False
    monkeypatch.setattr(references, "clipboard_text", lambda: "plain text")
    e = _Event()
    ctrl_v(e)
    assert e.current_buffer.text == "plain text"

    e = _Event(str(a))
    paste(e)
    assert asked[-1] == [str(a)] and e.current_buffer.text == ""
    e = _Event("just words\r\nmore")
    paste(e)
    assert e.current_buffer.text == "just words\nmore"
