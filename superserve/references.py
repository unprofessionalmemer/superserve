"""References: images you give the agent, from the clipboard or a file.

The clipboard is read with wl-paste (Wayland), xclip (X11) or osascript
(macOS). A reference is kept as a file under the data folder and named in
the user's message, so a saved conversation stays small. A model that can see
images gets the image itself; for one that can't (ornith, qwen2.5-coder), a
vision model reads it once and the description goes in its place."""
import base64
import hashlib
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

MAX_BYTES = 20 * 1024 * 1024
IMAGE_TYPES = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif",
               "image/webp": "webp", "image/bmp": "bmp"}
EXTENSIONS = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif",
              "webp": "image/webp", "bmp": "image/bmp"}
DEFAULT_VISION_MODEL = "mimo-v2.6"
DESCRIBE_PROMPT = (
    "You are reading an image for a coding assistant that can't see it. Describe it so "
    "the assistant can work from your words alone:\n"
    "- First say in one line what it is (a screenshot of an app, an error, a design "
    "mockup, a diagram, a photo...).\n"
    "- Transcribe every piece of text exactly as written: code, error messages, terminal "
    "output, labels, buttons, menu items, numbers.\n"
    "- Describe the layout from top to bottom and left to right: sections, sizes, "
    "alignment, spacing, colors (with hex values if you can tell), fonts, icons.\n"
    "- Note anything that looks wrong or unusual (overlaps, cut-off text, errors).\n"
    "Be complete and exact; don't guess at what you can't read.")


class RefError(Exception):
    """Why an image couldn't be read; the message is meant for the user."""


# -- getting the image ---------------------------------------------------------
def _run(cmd, timeout=10):
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RefError(f"couldn't run {cmd[0]}: {e}")
    return p.returncode, p.stdout, p.stderr.decode(errors="replace").strip()


def _from_uri_list(text):
    """The first image file in a text/uri-list or a pasted path."""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        path = urllib.parse.unquote(line[7:]) if line.startswith("file://") else line
        if os.path.isfile(path) and _mime_of(path):
            return path
    return None


def _pick_type(types):
    for want in ("image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"):
        if want in types:
            return want
    return next((t for t in types if t.startswith("image/")), None)


def _linux_clipboard():
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        code, out, err = _run(["wl-paste", "--list-types"])
        if code != 0:
            raise RefError("the clipboard is empty" if "nothing" in err.lower() or not err
                                 else f"wl-paste failed: {err}")
        types = out.decode(errors="replace").split()
        kind = _pick_type(types)
        if kind:
            code, data, err = _run(["wl-paste", "--no-newline", "--type", kind], timeout=20)
            if code == 0 and data:
                return data, kind, "clipboard"
        if "text/uri-list" in types:
            _, out, _ = _run(["wl-paste", "--no-newline", "--type", "text/uri-list"])
            path = _from_uri_list(out.decode(errors="replace"))
            if path:
                return load_file(path)
        raise RefError("there's no image on the clipboard (copy an image or a "
                             "screenshot first)")
    if os.environ.get("DISPLAY") and shutil.which("xclip"):
        code, out, err = _run(["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"])
        if code != 0:
            raise RefError("the clipboard is empty")
        types = out.decode(errors="replace").split()
        kind = _pick_type(types)
        if kind:
            code, data, err = _run(["xclip", "-selection", "clipboard", "-t", kind, "-o"],
                                   timeout=20)
            if code == 0 and data:
                return data, kind, "clipboard"
        if "text/uri-list" in types:
            _, out, _ = _run(["xclip", "-selection", "clipboard", "-t", "text/uri-list", "-o"])
            path = _from_uri_list(out.decode(errors="replace"))
            if path:
                return load_file(path)
        raise RefError("there's no image on the clipboard (copy an image or a "
                             "screenshot first)")
    if os.environ.get("WAYLAND_DISPLAY"):
        raise RefError("reading the clipboard needs wl-clipboard: install the "
                             "wl-clipboard package")
    if os.environ.get("DISPLAY"):
        raise RefError("reading the clipboard needs xclip: install the xclip package")
    raise RefError("there's no desktop session to read a clipboard from; use "
                         "/ref <file> instead")


_MAC_SCRIPT = '''
on run argv
    set out to POSIX file (item 1 of argv)
    try
        set img to the clipboard as «class PNGf»
    on error
        try
            set f to the clipboard as «class furl»
            return "file:" & POSIX path of f
        on error
            return "none"
        end try
    end try
    set fh to open for access out with write permission
    set eof fh to 0
    write img to fh
    close access fh
    return "png"
end run
'''


def _mac_clipboard():
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "clipboard.png")
        code, out, err = _run(["osascript", "-e", _MAC_SCRIPT, target], timeout=20)
        answer = out.decode(errors="replace").strip()
        if code != 0:
            raise RefError(f"couldn't read the clipboard: {err or answer}")
        if answer == "png":
            with open(target, "rb") as f:
                return f.read(), "image/png", "clipboard"
        if answer.startswith("file:"):
            path = answer[5:]
            if _mime_of(path):
                return load_file(path)
    raise RefError("there's no image on the clipboard (copy an image, or take a "
                         "screenshot with Cmd+Ctrl+Shift+4)")


def grab_clipboard():
    """(bytes, mime type, where it came from) for the image on the clipboard."""
    if sys.platform == "darwin":
        return _mac_clipboard()
    if sys.platform.startswith("win"):
        raise RefError("reading the clipboard isn't supported on Windows yet; use "
                             "/ref <file> instead")
    return _linux_clipboard()


def image_paths(text):
    """The image files a paste names, or None if it's ordinary text. A file
    manager's copied files and a file dragged onto the terminal arrive as
    paths (maybe quoted, maybe file:// links), one or several. Only full
    paths count, so typing "logo.png" stays text."""
    text = (text or "").strip()
    if not text or len(text) > 8192:
        return None

    def image(item):
        item = item.strip()
        if item.startswith("file://"):
            item = urllib.parse.unquote(item[7:])
        item = os.path.expanduser(item)
        return item if os.path.isabs(item) and os.path.isfile(item) and _mime_of(item) else None
    lines = [l for l in text.splitlines() if l.strip()]
    found = [image(l.strip().strip("'\"")) for l in lines]
    if all(found):
        return found
    try:
        found = [image(p) for p in shlex.split(text)]
    except ValueError:
        return None
    return found if found and all(found) else None


def clipboard_text():
    """The text on the system clipboard, or "" (for pasting text with Ctrl+V)."""
    if sys.platform == "darwin":
        cmds = [["pbpaste"]]
    elif os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        cmds = [["wl-paste", "--no-newline", "--type", "text"]]  # text only, never image bytes
    elif os.environ.get("DISPLAY") and shutil.which("xclip"):
        cmds = [["xclip", "-selection", "clipboard", "-o"]]
    else:
        return ""
    for cmd in cmds:
        try:
            code, out, _err = _run(cmd)
        except RefError:
            continue
        if code == 0 and out:
            return out.decode("utf-8", errors="replace")
    return ""


def _mime_of(path):
    return EXTENSIONS.get(os.path.splitext(path)[1].lower().lstrip("."))


def is_image_path(path):
    return bool(_mime_of(str(path or "")))


def load_file(path):
    """(bytes, mime type, file name) for an image file."""
    path = os.path.expanduser(str(path))
    if not os.path.isfile(path):
        raise RefError(f"there's no file at {path}")
    data = open(path, "rb").read(MAX_BYTES + 1)
    kind = _sniff(data) or _mime_of(path)
    if not kind:
        raise RefError(f"{os.path.basename(path)} isn't an image SuperServe can read "
                             "(PNG, JPEG, GIF, WebP or BMP)")
    return data, kind, os.path.basename(path)


# -- what's in it --------------------------------------------------------------
def _sniff(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] == b"BM":
        return "image/bmp"
    return None


def image_size(data):
    """(width, height) from the image's header, or None."""
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">II", data[16:24])
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return struct.unpack("<HH", data[6:10])
        if data[:2] == b"BM":
            w, h = struct.unpack("<ii", data[18:26])
            return w, abs(h)
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            chunk = data[12:16]
            if chunk == b"VP8X":
                return (1 + int.from_bytes(data[24:27], "little"),
                        1 + int.from_bytes(data[27:30], "little"))
            if chunk == b"VP8L":
                b = int.from_bytes(data[21:25], "little")
                return (b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1
            if chunk == b"VP8 ":
                w, h = struct.unpack("<HH", data[26:30])
                return w & 0x3FFF, h & 0x3FFF
        if data[:3] == b"\xff\xd8\xff":
            i = 2
            while i < len(data) - 9:
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB,
                              0xCD, 0xCE, 0xCF):
                    h, w = struct.unpack(">HH", data[i + 5:i + 9])
                    return w, h
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    except (struct.error, IndexError):
        pass
    return None


def _store_dir():
    from . import config
    d = config.data_dir() / "references"
    d.mkdir(parents=True, exist_ok=True)
    return d


def make(data, kind, source):
    """Keep an image as a reference: a dict saved with the message."""
    if not data:
        raise RefError("the image is empty")
    if len(data) > MAX_BYTES:
        raise RefError(f"the image is too big ({len(data) / 1e6:.0f} MB; up to "
                             f"{MAX_BYTES // (1024 * 1024)} MB)")
    kind = _sniff(data) or kind
    if kind not in IMAGE_TYPES:
        raise RefError(f"{kind} isn't an image type SuperServe can read")
    digest = hashlib.sha1(data).hexdigest()[:16]
    path = _store_dir() / f"{digest}.{IMAGE_TYPES[kind]}"
    if not path.exists():
        path.write_bytes(data)
    size = image_size(data)
    return {"path": str(path), "mime": kind, "source": source, "bytes": len(data),
            "width": size[0] if size else None, "height": size[1] if size else None}


def from_clipboard():
    return make(*grab_clipboard())


def from_file(path):
    return make(*load_file(path))


def label(ref, n=None):
    """'1: clipboard, PNG 1280×720' for showing a reference."""
    kind = IMAGE_TYPES.get(ref.get("mime"), "image").upper()
    dims = f" {ref['width']}×{ref['height']}" if ref.get("width") else ""
    head = f"{n}: " if n is not None else ""
    return f"{head}{ref.get('source', 'image')}, {kind}{dims}"


def data_url(ref):
    with open(ref["path"], "rb") as f:
        data = f.read()
    return f"data:{ref['mime']};base64,{base64.b64encode(data).decode()}"


# -- reading it ----------------------------------------------------------------
def vision_model():
    from . import config
    try:
        return config.get("vision_model") or DEFAULT_VISION_MODEL
    except KeyError:
        return DEFAULT_VISION_MODEL


def describe(host, ref, question=None, cancel=None):
    """What a vision model sees in the image, as text for a model that can't
    see. Raises RefError if no vision model can be reached."""
    model = vision_model()
    prompt = DESCRIBE_PROMPT + (f"\n\nThe user's message that came with it: {question}"
                                if question else "")
    from . import providers
    if providers.is_cloud(model):
        return _describe_cloud(model, ref, prompt, cancel)
    with open(ref["path"], "rb") as f:
        image = base64.b64encode(f.read()).decode()
    payload = {"model": model, "stream": False, "think": False,  # reasoning: 2x slower here
               "messages": [{"role": "user", "content": prompt, "images": [image]}]}
    answer = None
    for _ in range(2):
        req = urllib.request.Request(f"{host}/api/chat", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                if cancel is not None:
                    cancel.attach(resp)
                answer = json.loads(resp.read().decode())
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if "think" in body and "think" in payload:
                del payload["think"]  # a model without reasoning refuses the switch
                continue
            if e.code == 404 or "not found" in body:
                raise RefError(f"reading images needs {model}, which isn't downloaded: "
                               f"superserve models pull {model}")
            raise RefError(f"{model} couldn't read the image: {body[:200]}")
        except OSError as e:
            raise RefError(f"couldn't reach Ollama to read the image: {e}")
    text = ((answer or {}).get("message") or {}).get("content") or ""
    text = text.strip()
    if not text:
        raise RefError(f"{model} gave no description of the image")
    return text


def _describe_cloud(model, ref, prompt, cancel=None):
    """describe() with a cloud vision model (vision_model set to e.g.
    openai/gpt-5-mini)."""
    from . import providers
    payload = {"model": model, "stream": False, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": data_url(ref)}}]}]}
    try:
        url, headers, body = providers.route("", payload)
    except providers.KeyMissing as e:
        raise RefError(f"reading images: {e}")
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            if cancel is not None:
                cancel.attach(resp)
            answer = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise RefError(f"{model} couldn't read the image (error {e.code}): "
                       f"{e.read().decode(errors='replace')[:200]}")
    except OSError as e:
        raise RefError(f"couldn't reach {model} to read the image: {e}")
    choices = (answer or {}).get("choices") or [{}]
    text = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not text:
        raise RefError(f"{model} gave no description of the image")
    return text


def describe_file(host, path, cancel=None):
    """For the read tool: an image file as text."""
    ref = from_file(path)
    text = describe(host, ref, cancel=cancel)
    return (f"{path} is an image ({label(ref).split(', ', 1)[1]}). {vision_model()} read it:\n\n"
            f"{text}")


def prepare(history, host, sees_images, out=None, cancel=None):
    """Before a turn: for a model that can't see, have every reference in the
    conversation read once (the description is kept with it)."""
    if sees_images:
        return
    for m in history:
        for n, ref in enumerate(m.get("references") or [], 1):
            if ref.get("description") or ref.get("error"):
                continue
            if out:
                out.wait(f"reading reference {n} with {vision_model()}")
            try:
                ref["description"] = describe(host, ref, question=str(m.get("content") or ""),
                                              cancel=cancel)
                ref["read_by"] = vision_model()
            except RefError as e:
                ref["error"] = str(e)
                if out:
                    out.line(f"⚠ reference {n}: {e}", "yellow")


def wire(message, sees_images):
    """A user message with references, as Ollama gets it: the images
    themselves for a model that can see, their descriptions otherwise."""
    refs = message.get("references")
    text = str(message.get("content") or "")
    if not refs:
        return message
    if sees_images:
        parts = [{"type": "text", "text": text}]
        for ref in refs:
            try:
                parts.append({"type": "image_url", "image_url": {"url": data_url(ref)}})
            except OSError:
                parts.append({"type": "text", "text": f"[reference {label(ref)}: the "
                                                      "image file is gone]"})
        return {"role": "user", "content": parts}
    lines = [text]
    for n, ref in enumerate(refs, 1):
        if ref.get("description"):
            lines.append(f"\n[Reference {label(ref, n)}, read for you by "
                         f"{ref.get('read_by', 'a vision model')} since you can't see images]\n"
                         f"{ref['description']}")
        else:
            lines.append(f"\n[Reference {label(ref, n)}: it couldn't be read"
                         f"{': ' + ref['error'] if ref.get('error') else ''}]")
    return {"role": "user", "content": "\n".join(lines)}
