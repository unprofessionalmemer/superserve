"""References: images from the clipboard or a file, read by the model itself
or described by a vision model. No real clipboard, Ollama or GPU."""
import base64
import io
import json
import struct
import zlib
from unittest import mock

import pytest

from superserve import chat, references


def png(w=3, h=2):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


JPEG = (b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
        + b"\xff\xc0" + struct.pack(">HBHH", 17, 8, 480, 640) + b"\x00" * 12 + b"\xff\xd9")
GIF = b"GIF89a" + struct.pack("<HH", 32, 16) + b"\x00" * 20
WEBP = b"RIFF" + b"\x00" * 4 + b"WEBPVP8X" + b"\x00" * 8 + (99).to_bytes(3, "little") \
    + (49).to_bytes(3, "little")


@pytest.mark.parametrize("data,size", [(png(3, 2), (3, 2)), (JPEG, (640, 480)),
                                       (GIF, (32, 16)), (WEBP, (100, 50))])
def test_image_sizes_come_from_the_header(data, size):
    assert references.image_size(data) == size


def fake_run(answers):
    """answers: {first two words of the command: (code, stdout)}"""
    def run(cmd, timeout=10):
        for key, (code, out) in answers.items():
            if " ".join(cmd).startswith(key):
                return code, out, ""
        return 1, b"", "no"
    return run


def test_wayland_clipboard_image(monkeypatch):
    monkeypatch.setattr(references.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(references.shutil, "which", lambda name: "/usr/bin/" + name)
    run = fake_run({"wl-paste --list-types": (0, b"image/png\nimage/jpeg\ntext/html\n"),
                    "wl-paste --no-newline --type image/png": (0, png(3, 2))})
    with mock.patch.object(references, "_run", run):
        ref = references.from_clipboard()
    assert ref["mime"] == "image/png" and (ref["width"], ref["height"]) == (3, 2)
    assert ref["source"] == "clipboard" and open(ref["path"], "rb").read() == png(3, 2)
    assert references.label(ref, 1) == "1: clipboard, PNG 3×2"


def test_a_copied_image_file_counts(monkeypatch, tmp_path):
    shot = tmp_path / "my shot.png"
    shot.write_bytes(png(5, 4))
    monkeypatch.setattr(references.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(references.shutil, "which", lambda name: "/usr/bin/" + name)
    uri = ("file://" + str(shot).replace(" ", "%20")).encode()
    run = fake_run({"wl-paste --list-types": (0, b"text/uri-list\ntext/plain\n"),
                    "wl-paste --no-newline --type text/uri-list": (0, uri)})
    with mock.patch.object(references, "_run", run):
        ref = references.from_clipboard()
    assert ref["source"] == "my shot.png" and ref["width"] == 5


def test_no_image_on_the_clipboard(monkeypatch):
    monkeypatch.setattr(references.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(references.shutil, "which", lambda name: "/usr/bin/" + name)
    with mock.patch.object(references, "_run", fake_run({"wl-paste --list-types": (0, b"text/plain\n")})):
        with pytest.raises(references.RefError, match="no image on the clipboard"):
            references.from_clipboard()


def test_missing_wl_clipboard_says_what_to_install(monkeypatch):
    monkeypatch.setattr(references.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(references.shutil, "which", lambda name: None)
    with pytest.raises(references.RefError, match="wl-clipboard"):
        references.from_clipboard()


def test_x11_clipboard(monkeypatch):
    monkeypatch.setattr(references.sys, "platform", "linux")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(references.shutil, "which", lambda name: "/usr/bin/" + name)
    run = fake_run({"xclip -selection clipboard -t TARGETS": (0, b"TARGETS\nimage/png\n"),
                    "xclip -selection clipboard -t image/png": (0, png(7, 7))})
    with mock.patch.object(references, "_run", run):
        assert references.from_clipboard()["width"] == 7


def test_mac_clipboard(monkeypatch):
    monkeypatch.setattr(references.sys, "platform", "darwin")

    def run(cmd, timeout=10):
        assert cmd[0] == "osascript" and "PNGf" in cmd[2]
        with open(cmd[3], "wb") as f:  # the script writes the image to the file it's given
            f.write(png(9, 8))
        return 0, b"png\n", ""
    with mock.patch.object(references, "_run", run):
        ref = references.from_clipboard()
    assert (ref["width"], ref["height"]) == (9, 8)


def test_files_must_be_images(tmp_path):
    (tmp_path / "notes.txt").write_text("hi")
    with pytest.raises(references.RefError, match="isn't an image"):
        references.from_file(tmp_path / "notes.txt")
    with pytest.raises(references.RefError, match="no file"):
        references.from_file(tmp_path / "gone.png")


def ref_for(data=None):
    return references.make(data or png(), "image/png", "clipboard")


def test_a_model_that_sees_gets_the_image():
    ref = ref_for()
    wired = references.wire({"role": "user", "content": "fix this", "references": [ref]}, True)
    text, image = wired["content"]
    assert text == {"type": "text", "text": "fix this"}
    assert image["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(png()).decode()
    assert "references" not in wired


def test_a_model_that_cant_see_gets_the_description():
    ref = dict(ref_for(), description="A login form. Text: 'Sign in'.", read_by="mimo-v2.6")
    wired = references.wire({"role": "user", "content": "fix this", "references": [ref]}, False)
    assert wired["content"].startswith("fix this\n")
    assert "[Reference 1: clipboard, PNG 3×2, read for you by mimo-v2.6" in wired["content"]
    assert "A login form. Text: 'Sign in'." in wired["content"]


def _text(t):
    return io.BytesIO(("data: " + json.dumps({"choices": [{"delta": {"content": t}}]})
                       + "\n\ndata: [DONE]\n\n").encode())


@pytest.mark.parametrize("sees", [False, True])
def test_a_turn_with_a_reference(monkeypatch, sees):
    sent, described = [], []
    monkeypatch.setattr(chat, "sees_images", lambda host, model: sees)
    monkeypatch.setattr(references, "describe",
                        lambda host, ref, question=None, cancel=None:
                        described.append(question) or "A red button labelled OK.")

    def fake_open(url, payload):
        sent.append(payload)
        return _text("The button is red.")
    history = [{"role": "user", "content": "what color is it?", "references": [ref_for()]}]
    with mock.patch.object(chat, "_open", fake_open):
        assert chat.agent_turn("http://h", "m", history) == "The button is red."
    user = sent[0]["messages"][0]
    if sees:
        assert described == [] and user["content"][1]["type"] == "image_url"
    else:
        assert described == ["what color is it?"]  # read once, with the question
        assert "A red button labelled OK." in user["content"]
        assert history[0]["references"][0]["description"] == "A red button labelled OK."
    assert "references" not in user


def test_a_reference_is_read_only_once(monkeypatch):
    calls = []
    monkeypatch.setattr(chat, "sees_images", lambda host, model: False)
    monkeypatch.setattr(references, "describe",
                        lambda host, ref, question=None, cancel=None: calls.append(1) or "desc")
    history = [{"role": "user", "content": "look", "references": [ref_for()]}]
    with mock.patch.object(chat, "_open", lambda u, p: _text("ok")):
        chat.agent_turn("http://h", "m", history)
        history.append({"role": "user", "content": "and now?"})
        chat.agent_turn("http://h", "m", history)
    assert calls == [1]


def test_no_vision_model_is_explained(monkeypatch):
    monkeypatch.setattr(chat, "sees_images", lambda host, model: False)
    lines = []

    class Out:
        def __getattr__(self, name):
            return lambda *a, **k: None

        def line(self, t, style=None):
            lines.append(t)

    def describe(host, ref, question=None, cancel=None):
        raise references.RefError("reading images needs mimo-v2.6, which isn't downloaded: "
                                  "superserve models pull mimo-v2.6")
    monkeypatch.setattr(references, "describe", describe)
    sent = []
    history = [{"role": "user", "content": "look", "references": [ref_for()]}]
    with mock.patch.object(chat, "_open", lambda u, p: sent.append(p) or _text("ok")):
        chat.agent_turn("http://h", "m", history, out=Out())
    assert any("superserve models pull mimo-v2.6" in t for t in lines)
    assert "it couldn't be read: reading images needs mimo-v2.6" in sent[0]["messages"][0]["content"]


def test_the_read_tool_reads_images(monkeypatch, tmp_path):
    shot = tmp_path / "ui.png"
    shot.write_bytes(png(4, 4))
    monkeypatch.setattr(references, "describe",
                        lambda host, ref, question=None, cancel=None: "A 4x4 red square.")
    ok, out = chat._run_tool("http://h", "read", {"path": str(shot)}, None)
    assert ok and out.startswith(f"{shot} is an image (PNG 4×4). mimo-v2.6 read it:")
    assert out.endswith("A 4x4 red square.")
    (tmp_path / "a.py").write_text("x = 1\n")
    ok, out = chat._run_tool("http://h", "read", {"path": str(tmp_path / "a.py")}, None)
    assert ok and "x = 1" in out


def test_ref_command_and_next_message(monkeypatch, tmp_path):
    shot = tmp_path / "shot.png"
    shot.write_bytes(png(6, 3))
    s = chat.ChatSession("m", host="http://h", cwd=str(tmp_path))
    said = []
    chat._handle_slash("/ref shot.png", s, say=said.append)
    assert "reference 1: shot.png, PNG 6×3 added" in said[-1]
    chat._handle_slash("/ref shot.png", s, say=said.append)
    assert "already a reference" in said[-1]
    chat._handle_slash("/ref list", s, say=said.append)
    assert "1: shot.png, PNG 6×3" in said[-1]
    message = s.user_message("make it look like this")
    assert message["references"][0]["width"] == 6 and s.references == []
    assert "references" not in s.user_message("thanks")
    chat._handle_slash("/ref shot.png", s, say=said.append)
    chat._handle_slash("/ref clear", s, say=said.append)
    assert s.references == [] and "removed 1 reference" in said[-1]


def test_clipboard_errors_are_shown(monkeypatch):
    s = chat.ChatSession("m", host="http://h")
    monkeypatch.setattr(references, "grab_clipboard",
                        mock.Mock(side_effect=references.RefError("the clipboard is empty")))
    said = []
    chat._handle_slash("/ref", s, say=said.append)
    assert "couldn't add a reference: the clipboard is empty" in said[-1]


def test_describe_asks_ollama_without_reasoning(monkeypatch):
    ref = ref_for()
    seen = []

    def urlopen(req, timeout=None):
        body = json.loads(req.data)
        seen.append(body)
        if "think" in body and len(seen) == 1 and req.full_url.endswith("/api/chat"):
            assert body["messages"][0]["images"] == [base64.b64encode(png()).decode()]
            return io.BytesIO(json.dumps({"message": {"content": "A red image."}}).encode())
    monkeypatch.setattr(references.urllib.request, "urlopen", urlopen)
    assert references.describe("http://h", ref, question="what is it?") == "A red image."
    assert seen[0]["think"] is False and "what is it?" in seen[0]["messages"][0]["content"]


def test_describe_without_the_vision_model(monkeypatch):
    import urllib.error

    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {},
                                     io.BytesIO(b'{"error":"model \\"mimo-v2.6\\" not found"}'))
    monkeypatch.setattr(references.urllib.request, "urlopen", urlopen)
    with pytest.raises(references.RefError, match="superserve models pull mimo-v2.6"):
        references.describe("http://h", ref_for())
