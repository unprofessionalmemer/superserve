"""Full-screen SuperServe chat, built on Textual.

Layout:  top bar (model · folder)
         chat log (scrolls)            | side panel (model & hardware,
                                       |  speed, context, session,
                                       |  activity, files)
         input box
         status bar (live state · speed · context meter · keys)

The agent runs in a worker thread. It talks to the screen through
TuiRenderer, which queues events; the app drains that queue a few times a
second, so the model is never held up waiting on the screen.
"""

import collections
import functools
import itertools
import math
import os
import shutil
import sys
import subprocess
import threading
import time
from datetime import datetime

from rich.cells import cell_len
from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import constants, events, work
from textual.actions import SkipAction
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.color import Color
from textual.geometry import Region
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import (Button, ContentSwitcher, Input, Markdown, OptionList, Static,
                             TextArea)
from textual.widgets.markdown import MarkdownBlock
from textual.widgets.option_list import Option
from textual.content import Content

from . import accel, chat, config, memory, providers, title, tools, ui

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
SPIN_UP = "◜◠◝◞◡◟"          # the model loading into memory
SPIN_UP_COLOR = "#c792ea"
STILL = ui.STILL  # in place of a spinner while animations are off

KEYS_HELP = (
    ("Enter", "send"),
    ("Alt+Enter / Ctrl+J", "new line"),
    ("↑ / ↓", "earlier messages (at the top / bottom line)"),
    ("Esc", "stop the current reply"),
    ("Ctrl+K / Esc twice", "force stop: stop the model and free its memory at once "
                           "(also the ■ force stop button)"),
    ("Ctrl+A", "select everything in the text box (then type over it, or Ctrl+C / Ctrl+X)"),
    ("Ctrl+C", "copy the selected text (or stop the reply if nothing is selected)"),
    ("Select + right-click", "select text (drag over it), then right-click it: reply to "
                             "it, copy it, or ask the model to elaborate on it"),
    ("  hold & drag", "hold the right button, drag onto an option and let go to pick it"),
    ("Ctrl+B", "show / hide the side panel"),
    ("Ctrl+T", "toggle auto-approve"),
    ("Ctrl+L", "new conversation"),
    ("Ctrl+V", "paste: an image on the clipboard (or image files) becomes a reference, "
               "text is pasted as usual"),
    ("Ctrl+R", "add the image on the clipboard as a reference (/ref)"),
    ("Ctrl+Q", "quit (Ctrl+D on an empty line too)"),
)


# ---------------------------------------------------------------------------
# Bridge from the agent thread to the screen
# ---------------------------------------------------------------------------

class TuiRenderer:
    """The renderer interface agent_turn expects, queuing events for the app."""

    def __init__(self, app):
        self.app = app
        self.wrote_text = False

    def _put(self, *event):
        self.app.events.append(event)

    def text(self, frag):
        if frag:
            self.wrote_text = True
            self._put("text", frag)

    def drop_tail(self, count):
        """Take back the last `count` characters of the reply (a loop)."""
        self._put("drop_tail", count)

    def wait(self, label="thinking"):
        self.app.set_state("wait", label)

    def progress(self, tokens, seconds):
        self.app.live_tokens = tokens
        self.app.live_seconds = seconds
        if self.app.state != "stream":
            self.app.set_state("stream")

    def reasoning(self, frag):
        if frag:
            self._put("reasoning", frag)

    def stats(self, stats):
        self._put("stats", dict(stats))

    def line(self, text, style=None):
        self._put("note", str(text), style)

    def tool_call(self, name, args):
        self._put("tool_call", name, args)

    def tool_result(self, name, ok, output):
        self._put("tool_result", name, ok, output)

    def declined(self):
        self._put("declined")

    def flush(self):
        pass

    def end(self):
        pass

    def subagent(self, kind, data):
        self._put("helper", kind, data)


class TuiConfirm:
    """confirm(name, args) for agent_turn: asks in a dialog and waits."""

    def __init__(self, app, auto_approve=False):
        self.app = app
        self.state = {"allow_all": auto_approve}

    def __call__(self, name, args):
        if name not in tools.ASK_FIRST or self.state["allow_all"]:
            return True
        holder = {"answer": None, "done": threading.Event(), "who": chat.requester()}
        self.app.events.append(("confirm", name, args, holder))
        while not holder["done"].wait(0.1):
            if self.app.closing or (self.app.cancel is not None and self.app.cancel.is_set()):
                return False
        answer = holder["answer"]
        if answer == "always":
            self.state["allow_all"] = True
            self.app.call_from_thread(self.app.refresh_details)
            return True
        return answer == "yes"


class TuiAsk:
    """ask(questions) for agent_turn: opens the question dialog and waits."""

    def __init__(self, app):
        self.app = app

    def __call__(self, questions):
        holder = {"answer": None, "done": threading.Event()}
        self.app.events.append(("ask", questions, holder))
        while not holder["done"].wait(0.1):
            if self.app.closing or (self.app.cancel is not None and self.app.cancel.is_set()):
                return None
        return holder["answer"]


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

def copy_text(app, text):
    """Put text on the clipboard: through the terminal (OSC 52), and with the
    system's own tool where there is one, as not every terminal passes OSC 52 on."""
    app.copy_to_clipboard(text)
    _system_copy(text)


def _system_copy(text):
    tools_ = []
    if os.environ.get("WAYLAND_DISPLAY"):
        tools_.append(["wl-copy"])
    if os.environ.get("DISPLAY"):
        tools_.append(["xclip", "-selection", "clipboard"])
    if sys.platform == "darwin":
        tools_.append(["pbcopy"])
    for cmd in tools_:
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode(), timeout=3,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except (OSError, subprocess.SubprocessError):
                continue


def quote(text, limit=1500):
    """Text as a markdown quote, cut short past `limit` characters."""
    text = text.strip()
    if len(text) > limit:
        text = text[:limit].rstrip() + " …"
    return "\n".join("> " + line if line.strip() else ">" for line in text.splitlines())


def _paint(widget, content, layout=None):
    """Update a widget that redraws often, as cheaply as can be:
    - not at all when nothing changed (every repaint goes to the terminal,
      and behind a dialog it redraws the whole screen)
    - without a layout of the whole screen (costly, and more so the longer
      the chat) unless the text's shape changed; a new colour or spinner
      frame doesn't change it."""
    if isinstance(content, Text) and content == getattr(widget, "_painted", None):
        return
    widget._painted = content.copy() if isinstance(content, Text) else None
    if layout is None:
        shape = (content.cell_len, content.plain.count("\n")) if isinstance(content, Text) else None
        layout = shape is None or shape != getattr(widget, "_shape", None)
        widget._shape = shape
    widget.update(content, layout=layout)


def _pulse(now, period):
    """0..1..0 over `period` seconds, smoothly."""
    return (math.sin(2 * math.pi * now / period) + 1) / 2


def _ease(t):
    return 1 - (1 - t) ** 3


def _level(x, steps=12):
    """x (0..1) in a few steps: a glow that only repaints when it visibly
    changes, not every frame."""
    return round(x * steps) / steps


class JumpDown(Static):
    """"↓ new output below": shown above the input box while you're scrolled
    up and the reply goes on. Click it to jump to the end."""

    def on_click(self):
        self.app.jump_to_end()


class FadeIn:
    """Fades its text in when it appears in the chat (unless animations are
    off). The app's frame timer moves the fade along."""

    FADE, FROM = 0.35, 0.15

    def on_mount(self):
        fading = getattr(self.app, "fading", None)
        if fading is not None and getattr(self.app, "motion", False):
            self.styles.text_opacity = self.FROM
            fading[self] = time.monotonic()

    def fade_step(self, began, now):
        """Move the fade on; False once it's done."""
        p = (now - began) / self.FADE
        if p >= 1 or not self.is_attached:
            self.styles.text_opacity = 1.0
            return False
        self.styles.text_opacity = self.FROM + (1 - self.FROM) * _ease(p)
        return True


CARET, CARET_STYLE = "▍", "bold #5fd7ff"


class CaretBlock:
    """A markdown block that can show the caret, ▍ after its last word, while
    the reply is being written. The caret goes on what's drawn, never into the
    markdown, so it can't change how the reply reads.
    caret: None (none), True (shown) or False (blinked off: a space, so the
    text keeps its shape and needs no layout)."""

    caret = None

    def set_content(self, content):
        self._content = content
        self.update(self._with_caret(content))

    def _with_caret(self, content):
        if self.caret is None:
            return content
        return content + Content.styled(CARET if self.caret else " ", CARET_STYLE)

    def show_caret(self, state, layout=True):
        if state == self.caret or not self.is_attached:
            return
        self.caret = state
        self.update(self._with_caret(self._content), layout=layout)


class ReplyMarkdown(Markdown):
    """A reply's markdown: each new paragraph, list or heading fades in as
    it's written, and the last one carries the caret."""

    _fading = {}

    def get_block_class(self, block_name):
        base = super().get_block_class(block_name)
        if base not in self._fading:
            # Blocks that draw their own text can carry the caret (code
            # fences draw theirs differently).
            caret = (CaretBlock,) if base.set_content is MarkdownBlock.set_content else ()
            self._fading[base] = type(base.__name__, (FadeIn, *caret, base), {})
        return self._fading[base]


class UserMessage(FadeIn, Static):
    def __init__(self, text, refs=()):
        from . import references
        self.text = text
        t = Text("› ", style="bold cyan")
        quoted, rest = _split_quote(text)
        if quoted:
            t.append(quoted + ("\n  " if rest else ""), style="dim")
        t.append(rest)
        for n, ref in enumerate(refs or (), 1):
            t.append(f"\n  ⎘ reference {references.label(ref, n)}", style="dim cyan")
        super().__init__(t, classes="user")


def _split_quote(text):
    """("> quoted lines", the rest) for a message that starts with a quote."""
    lines = text.split("\n")
    n = 0
    while n < len(lines) and lines[n].startswith(">"):
        n += 1
    if not n:
        return "", text
    return "\n  ".join(lines[:n]), "\n".join(lines[n:]).strip()


ELABORATE = ("Elaborate on this part of your reply: go into more depth, and give "
             "examples where they help.\n\n")


def elaborated(text):
    """The quoted text of an Elaborate request, or None for other messages."""
    if not text.startswith(ELABORATE):
        return None
    lines = text[len(ELABORATE):].split("\n")
    return "\n".join(line[2:] if line.startswith("> ") else line.lstrip(">")
                     for line in lines).strip()


class ElaborateLine(FadeIn, Static):
    """An Elaborate request in the chat, kept short: the model gets the whole
    instruction, the chat shows "↪ User requested elaboration: …"."""

    SHOWN = 140  # characters of the selection shown

    def __init__(self, about, text=None):
        self.text = text or ELABORATE + quote(about)
        flat = " ".join(about.split())
        if len(flat) > self.SHOWN:
            flat = flat[:self.SHOWN].rstrip() + "…"
        t = Text("↪ ", style="dim")
        t.append("User requested elaboration: ", style="dim")
        t.append(flat, style="dim italic")
        super().__init__(t, classes="elaborate")


class Note(FadeIn, Static):
    """A line from SuperServe itself (command output, errors, notices)."""

    def __init__(self, renderable, kind="info"):
        if isinstance(renderable, str):
            renderable = Text.from_markup(renderable)
        super().__init__(renderable, classes=f"note {kind}")


class ToolLine(FadeIn, Static):
    """⏺ bash  ls -la  ⠹ 4s   while it runs, then   ✓ bash  ls -la
                                                    ⎿ result summary
    The ✓ (or ✗, or ⊘ when declined) glows for a moment, then settles."""

    FLASH = 0.8
    OK, BAD, SKIP = (95, 215, 135), (255, 95, 95), (255, 200, 60)
    GREY = (140, 140, 140)

    def __init__(self, name, args):
        self.tool = name
        self.args_text = ui._summarize_args(name, args)
        self.head = self._head("⏺", "cyan")
        self.result = None       # (summary, style) once it's done
        self.finished_at = None  # while the result glows
        self.run_since = None    # when it started running
        self._key = None         # what the running line last showed
        super().__init__(self.head, classes="tool")

    def _head(self, icon, style):
        t = Text(style="cyan")  # as before: arguments and result read in cyan
        t.append(icon + " ", style=style)
        t.append(self.tool, style="bold cyan")
        t.append("  " + self.args_text)
        return t

    @property
    def done(self):
        return self.result is not None

    def tick(self, active, spin):
        """While it runs: a spinner and how long it has taken (from 1s on)."""
        now = time.monotonic()
        if active and self.run_since is None:
            self.run_since = now
        key = (spin, int(now - self.run_since)) if active else None
        if key == self._key:
            return
        self._key = key
        t = self.head.copy()
        if active:
            t.append(f"  {spin}", style="cyan")
            if key[1] >= 1:
                t.append(f" {key[1]}s", style="dim")
        _paint(self, t)

    def set_result(self, summary, style="dim", flash=False):
        self.result = (summary, style)
        self.finished_at = time.monotonic() if flash else None
        self.draw()

    def draw(self):
        summary, style = self.result
        if style == "red":
            icon, settled, rgb = "✗", "red", self.BAD
        elif style == "yellow":
            icon, settled, rgb = "⊘", "yellow", self.SKIP
        else:
            icon, settled, rgb = "✓", "green", self.OK
        amount = 0.0
        if self.finished_at is not None:
            amount = 1 - (time.monotonic() - self.finished_at) / self.FLASH
            if amount <= 0:
                amount, self.finished_at = 0.0, None
        t = self._head(icon, f"bold {_hex(_mix(rgb, (255, 255, 255), 0.5 * amount))}"
                       if amount else settled)
        if amount and style == "dim":
            line_style = _hex(_mix(self.GREY, rgb, amount))
        elif amount:
            line_style = f"bold {style}"
        else:
            line_style = style
        t.append("\n  ⎿ " + summary, style=line_style)
        _paint(self, t)


class _NoWidget:
    """Stands in for a widget that isn't mounted (yet or any more)."""

    def update(self, *args, **kwargs):
        pass


class Thinking(FadeIn, Static):
    """The model at work, shown in the chat: "⠋ thinking 4s", with a thinking
    model's reasoning streaming below it. Afterwards it shrinks to "∴ thought
    for 12s", which can be clicked to read the reasoning again."""

    TAIL = 6  # reasoning lines shown while it's thinking

    def __init__(self, label):
        self.label = label
        self.started = time.monotonic()
        self.ended = None
        self.reason = ""
        self.expanded = False
        super().__init__("", classes="thinking")

    @property
    def done(self):
        return self.ended is not None

    def add(self, text):
        self.reason += text

    def finish(self):
        self.ended = time.monotonic()
        self.draw()

    def draw(self, spin="⠋"):
        seconds = (self.ended or time.monotonic()) - self.started
        reason = self.reason.strip()
        t = Text()
        if not self.done:
            if self.label == chat.SPINNING_UP and spin != STILL:
                spin = SPIN_UP[int(time.monotonic() * 8) % len(SPIN_UP)]
            style = SPIN_UP_COLOR if self.label == chat.SPINNING_UP else "yellow"
            t.append(f"{spin} {self.label} {ui.fmt_seconds(seconds)}", style=style)
            if reason:
                lines = reason.splitlines()
                tail = "\n".join(lines[-self.TAIL:])
                if len(lines) > self.TAIL:
                    tail = "…\n" + tail
                t.append("\n" + tail, style="dim italic")
        else:
            t.append(f"∴ thought for {ui.fmt_seconds(seconds)}", style="dim")
            if self.expanded:
                t.append("  (click to hide)\n", style="dim")
                t.append(reason, style="dim italic")
            else:
                t.append("  (click to show)", style="dim")
        _paint(self, t)

    def on_click(self):
        if self.done and self.reason.strip():
            self.expanded = not self.expanded
            self.draw()


class CodeBlock(FadeIn, Static):
    """A code block from a reply, kept compact in the chat: one header line
    ("▸ css · 42 lines") that expands to the highlighted code when clicked.
    Short blocks start open. "copy" on the header copies the code."""

    OPEN_UP_TO = 8   # blocks this short are shown open
    TAIL = 3         # lines shown while it's being written
    COPY = "⧉ copy"
    COPIED, COPIED_FOR = "✓ copied", 1.5
    caret = None   # as in CaretBlock, while the block is being written

    def __init__(self, lang=""):
        self.lang = (lang or "").split()[0] if (lang or "").strip() else ""
        self.code = ""
        self.done = False
        self.expanded = False
        self._copy_at = None  # column where "copy" starts on the header
        self.copied_at = None
        super().__init__("", classes="code")
        self.draw()

    @property
    def lines(self):
        return self.code.rstrip("\n").count("\n") + 1 if self.code.strip() else 0

    def add(self, text):
        self.code += text
        self.draw()

    def finish(self):
        self.done = True
        self.expanded = self.lines <= self.OPEN_UP_TO
        self.draw()

    def _code_text(self, code, first=1):
        """Highlighted code as one Text, with line numbers for long blocks.
        (One Text, not a rich Syntax, so text can be selected in it.)"""
        from rich.syntax import Syntax
        code = code.rstrip("\n") or " "
        lines = Syntax(code, self.lang or "text", theme="monokai",
                       background_color="default").highlight(code).split("\n")
        numbered = self.lines > self.OPEN_UP_TO
        width = len(str(self.lines))
        out = Text()
        for i, line in enumerate(lines):
            if i:
                out.append("\n")
            if numbered:
                out.append(f"{first + i:>{width}}  ", style="dim")
            out.append_text(_no_background(line))
        return out

    def _gutter(self):
        return len(str(self.lines)) + 2 if self.lines > self.OPEN_UP_TO else 0

    def show_caret(self, state, layout=True):
        if state != self.caret and self.is_attached:
            self.caret = state
            self.draw()

    def draw(self):
        n = self.lines
        head = Text()
        if not self.done:
            head.append("▾ " if self.code else "▸ ", style="cyan")
            head.append(self.lang or "code", style="bold cyan")
            head.append(f" · writing… {n} line{'s' * (n != 1)}", style="dim")
            shown = self.code.rstrip("\n").splitlines()[-self.TAIL:]
            self._copy_at = None
            if "".join(shown).strip():
                head.append("\n").append_text(
                    self._code_text("\n".join(shown), first=max(n - len(shown) + 1, 1)))
            if self.caret is not None:
                head.append(" " + (CARET if self.caret else " "), style=CARET_STYLE)
            _paint(self, head)   # a caret blink keeps the shape: no layout
            return
        head.append("▾ " if self.expanded else "▸ ", style="cyan")
        head.append(self.lang or "code", style="bold cyan")
        head.append(f" · {n} line{'s' * (n != 1)}", style="dim")
        if n > self.OPEN_UP_TO:
            head.append("  click to " + ("collapse" if self.expanded else "expand"), style="dim")
        head.append("   ")
        self._copy_at = head.cell_len
        if self.copied_at is not None and time.monotonic() - self.copied_at < self.COPIED_FOR:
            head.append(self.COPIED, style="bold green")
        else:
            head.append(self.COPY, style="cyan")
        if self.expanded:
            head.append("\n").append_text(self._code_text(self.code))
        self.update(head)

    def get_selection(self, selection):
        """The selected text as code: without the header line (unless only it
        is selected) and without line numbers."""
        text = str(self.visual) if self.visual is not None else ""
        start_line, start_col = selection.start.transpose if selection.start else (0, 0)
        out = selection.extract(text).split("\n")
        if start_line == 0 and len(out) > 1:
            out, start_line, start_col = out[1:], 1, 0  # leave the header out
        gutter = self._gutter()
        if gutter and start_line >= 1:
            out = [line[max(gutter - (start_col if i == 0 else 0), 0):]
                   for i, line in enumerate(out)]
        return "\n".join(out), "\n"

    def on_click(self, event):
        if not self.done or self.text_selection is not None:
            return  # still being written, or the click ended a text selection
        if event.y == 0 and self._copy_at is not None and event.x >= self._copy_at:
            copy_text(self.app, self.code.rstrip("\n") + "\n")
            self.copied_at = time.monotonic()
            self.draw()
            self.set_timer(self.COPIED_FOR + 0.05, self.draw)  # back to "copy"
            return
        self.expanded = not self.expanded
        self.draw()


def _no_background(text):
    """Highlighted text without the colour theme's background behind each
    token, so it sits on the block's own background."""
    from rich.style import Style
    from rich.text import Span
    spans = []
    for span in text.spans:
        style = span.style if isinstance(span.style, Style) else Style.parse(str(span.style))
        if style.bgcolor is not None:
            style = Style(color=style.color, bold=style.bold, italic=style.italic,
                          underline=style.underline, dim=style.dim)
        spans.append(Span(span.start, span.end, style))
    text.spans = spans
    if isinstance(text.style, Style) and text.style.bgcolor is not None:
        text.style = Style(color=text.style.color)
    return text


_FENCE = ("```", "~~~")


def split_code(text):
    """A finished reply as parts: ("md", text) and ("code", lang, code)."""
    parts, md, code, lang = [], [], None, ""
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if code is None and stripped.startswith(_FENCE):
            if "".join(md).strip():
                parts.append(("md", "".join(md)))
            md, code, lang = [], [], stripped[3:].strip()
        elif code is not None and stripped.startswith(_FENCE) and not stripped.strip("`~"):
            parts.append(("code", lang, "".join(code)))
            code = None
        elif code is not None:
            code.append(line)
        else:
            md.append(line)
    if code is not None:
        parts.append(("code", lang, "".join(code)))
    elif "".join(md).strip():
        parts.append(("md", "".join(md)))
    return parts


def _result_summary(name, ok, output):
    output = (output or "").rstrip()
    lines = output.splitlines()
    if name == "ask_user" and ok:
        return ui.answers_summary(output), "cyan"
    if name == "accelgen":
        return ui.accel_result_summary(output), ("dim" if ok else "red")
    if name == "read" and ok and ui.image_read_summary(output):
        return ui.image_read_summary(output), "dim"
    if name == "read" and ok and lines:
        return f"read {max(len(lines) - 1, 0)} lines", "dim"
    if name in ("web_search", "web_fetch") and ok and lines:
        summary = ui.web_result_summary(name, output)
        return summary, "red" if summary.startswith("Error") else "dim"
    if not lines:
        return "(no output)", "dim"
    summary = lines[0][:200]
    if len(lines) > 1:
        summary += f"  … +{len(lines) - 1} lines"
    bad = not ok or summary.startswith("Error")
    return summary, "red" if bad else "dim"


class ChatInput(TextArea):
    """Multi-line input: Enter sends, Alt+Enter / Ctrl+J / Shift+Enter add a
    line, ↑ / ↓ on the first / last line go through earlier messages, Ctrl+A
    selects everything (Home still goes to the start of the line)."""

    BINDINGS = [Binding("ctrl+a", "select_all", "Select all", show=False)]

    class Submitted(Message):
        def __init__(self, text):
            super().__init__()
            self.text = text

    def __init__(self, history, **kw):
        super().__init__(soft_wrap=True, show_line_numbers=False, tab_behavior="focus",
                         compact=True, **kw)
        self.past_inputs = history
        self.hist_pos = None
        self.draft = ""
        self._last_escape = 0.0

    def action_paste(self):
        """Ctrl+V: an image on the clipboard becomes a reference; otherwise
        the clipboard's text is pasted."""
        if self.read_only:
            return
        paste = getattr(self.app, "paste_clipboard", None)
        if paste is None:
            super().action_paste()
            return
        paste(text_too=True)

    def insert_pasted(self, text):
        if text and (result := self._replace_via_keyboard(text, *self.selection)):
            self.move_cursor(result.end_location)

    async def _on_paste(self, event: events.Paste) -> None:
        """A paste from the terminal: image files it names (copied in a file
        manager, or dragged in) become references. An empty paste may mean
        the clipboard holds only an image (some terminals send nothing)."""
        app = self.app
        if hasattr(app, "paste_clipboard") and not self.read_only:
            from . import references
            paths = references.image_paths(event.text)
            if paths or not event.text.strip():
                event.stop()
                event.prevent_default()
                if paths:
                    app.add_reference_files(paths)
                else:
                    app.paste_clipboard(text_too=False)
                return
        await super()._on_paste(event)

    def _set_text(self, value):
        self.load_text(value)
        lines = value.split("\n")
        self.move_cursor((len(lines) - 1, len(lines[-1])))

    async def _on_key(self, event: events.Key) -> None:
        key = event.key
        newline = key in ("alt+enter", "shift+enter", "ctrl+j")
        if key == "escape":
            self._last_escape = time.monotonic()
            event.stop()
            event.prevent_default()
            return
        if key == "enter" and time.monotonic() - self._last_escape < 0.15:
            newline = True  # Alt+Enter arrives as Escape then Enter
        if newline:
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if key == "enter":
            event.stop()
            event.prevent_default()
            text = self.text
            if text.strip() or getattr(self.app, "has_references", lambda: False)():
                self.post_message(self.Submitted(text))
            return
        row, _ = self.cursor_location
        if key == "up" and row == 0 and self.past_inputs:
            event.stop()
            event.prevent_default()
            if self.hist_pos is None:
                self.draft = self.text
                self.hist_pos = len(self.past_inputs)
            if self.hist_pos > 0:
                self.hist_pos -= 1
                self._set_text(self.past_inputs[self.hist_pos])
            return
        if key == "down" and self.hist_pos is not None and row == self.document.line_count - 1:
            event.stop()
            event.prevent_default()
            self.hist_pos += 1
            if self.hist_pos >= len(self.past_inputs):
                self.hist_pos = None
                self._set_text(self.draft)
            else:
                self._set_text(self.past_inputs[self.hist_pos])
            return
        await super()._on_key(event)


class ContextMenu(ModalScreen):
    """The right-click menu: a short list at the mouse. Hold the right button
    and drag onto an option, then let go to pick it (letting go anywhere else
    closes the menu). After a quick right-click it stays open: then a click
    picks, and Esc or a click anywhere else closes it."""

    DEFAULT_CSS = """
    ContextMenu { background: transparent; }
    #ctx { width: auto; height: auto; border: round $accent; background: $surface;
           padding: 0; }
    #ctx OptionList { width: auto; min-width: 14; height: auto; border: none;
                      padding: 0; background: $surface; }
    """
    BINDINGS = [Binding("escape", "close", "Close", show=False)]

    def __init__(self, items, x, y):
        super().__init__()
        self.items, self.at = items, (x, y)
        self.held = True       # the right button that opened it is still down
        self.dragged = False

    def compose(self) -> ComposeResult:
        with Vertical(id="ctx"):
            yield OptionList(*[Option(label, id=key) for key, label in self.items])

    def on_mount(self):
        self.query_one(OptionList).focus()
        self.call_after_refresh(self._place)

    def _place(self):
        box = self.query_one("#ctx")
        w, h = box.outer_size
        x = max(0, min(self.at[0], self.size.width - w))
        y = max(0, min(self.at[1], self.size.height - h))
        box.styles.offset = (x, y)

    def on_option_list_option_selected(self, event):
        self.dismiss(event.option.id)

    def _option_at(self, x, y):
        """The index of the option at a screen position, or None."""
        options = self.query_one(OptionList)
        area = options.content_region
        if not area.contains(x, y):
            return None
        index = y - area.y + options.scroll_offset.y
        return index if 0 <= index < options.option_count else None

    def on_mouse_move(self, event):
        if not self.held or event.button != 3:
            return
        if (event.screen_x, event.screen_y) != self.at:
            self.dragged = True
        index = self._option_at(event.screen_x, event.screen_y)
        if index is not None:
            self.query_one(OptionList).highlighted = index

    def on_mouse_up(self, event):
        if not self.held or event.button != 3:
            return
        self.held = False
        if not self.dragged:
            return  # a quick right-click: the menu stays open
        index = self._option_at(event.screen_x, event.screen_y)
        if index is None:
            self.dismiss(None)
        else:
            self.dismiss(self.items[index][0])

    def on_mouse_down(self, event):
        box = self.query_one("#ctx")
        if not box.region.contains(event.screen_x, event.screen_y):
            self.dismiss(None)

    def action_close(self):
        self.dismiss(None)


class PulsingBorder:
    """A dialog whose border slowly brightens and dims, so it's noticed when
    you look back at the terminal."""

    PULSE = 1.8

    def start_pulse(self, box_id):
        self._pulse_box = self.query_one(box_id)
        kind, color = self._pulse_box.styles.border_top
        self._pulse_kind = kind or "thick"
        self._pulse_rgb = (color.r, color.g, color.b) if color.a else (255, 200, 60)
        if getattr(self.app, "motion", False):
            self.set_interval(0.1, self.pulse_frame)

    def pulse_frame(self):
        level = round(_pulse(time.monotonic(), self.PULSE) * 12) / 12  # 13 shades
        if level == getattr(self, "_pulse_level", None):
            return  # same shade as last frame: nothing to send
        self._pulse_level = level
        rgb = _mix(_mix(self._pulse_rgb, (0, 0, 0), 0.6), self._pulse_rgb, 0.35 + 0.65 * level)
        box = self._pulse_box
        edge = (self._pulse_kind, Color.parse(_hex(rgb)))
        for side in ("border_top", "border_right", "border_bottom", "border_left"):
            box.styles.set_rule(side, edge)
        # Repaint only the border: refreshing the whole box would redraw
        # everything inside it on every frame.
        (w, h), (x, y) = box.outer_size, box.content_offset
        box.refresh(Region(-x, -y, w, 1), Region(-x, h - 1 - y, w, 1),
                    Region(-x, -y, 1, h), Region(w - 1 - x, -y, 1, h))


def _rows(widget):
    """Rows a widget takes up, margins included (0 when it's hidden)."""
    if not widget.display:
        return 0
    margin = widget.styles.margin
    return widget.outer_size.height + margin.top + margin.bottom


class FitsTerminal:
    """A dialog that fits small terminals. Its scrolling parts shrink so the
    buttons always stay on screen; in a short terminal the buttons go flat
    (one row each) and hints are hidden; in a narrow one the buttons stack
    instead of running off the right edge.

    Fitting takes two passes: the first sets the shape (flat or stacked
    buttons), the second measures what that left and caps the scrolling
    parts to the rows that remain."""

    SHORT = 20          # rows: below this the dialog goes compact
    HEIGHT = 0.85       # the dialog's max-height, as a share of the screen

    def on_resize(self, event):
        self.call_after_refresh(self.fit)

    def fit(self):
        if not self.is_attached:
            return
        short = self.size.height < self.SHORT
        self.set_class(short, "-short")
        for row in self.query(".buttons"):
            buttons = list(row.query(Button))
            need = sum(max(16, cell_len(str(b.label)) + 2) + 2 for b in buttons)
            stacked = need > row.parent.content_size.width
            row.set_class(stacked, "-stacked")
            for b in buttons:
                b.compact = short or stacked
        for box in self.query("Input, OptionList"):
            box.compact = short   # no borders: two more rows for what's inside
        self.call_after_refresh(self._fit_heights)

    def _room(self, box, *fixed):
        """Rows left inside `box` once the `fixed` widgets have theirs."""
        limit = int(self.size.height * self.HEIGHT)
        return limit - box.styles.gutter.height - sum(_rows(w) for w in fixed)

    def _cap(self, widget, rows):
        rows = max(1, rows)
        if getattr(widget, "_fit_cap", None) != rows:
            widget._fit_cap = rows
            widget.styles.max_height = rows


class FlashAnswer:
    """The button you picked lights up for a moment before the dialog closes,
    so you see which answer went (by key or by click)."""

    FLASH = 0.25

    def answer_with(self, button_id, result):
        if getattr(self, "_answering", False):
            return  # already answered: a second key mustn't answer again
        self._answering = True
        if not getattr(self.app, "motion", False):
            self.dismiss(result)
            return
        for button in self.query(f"#{button_id}"):
            button.add_class("-chosen")

        def close():
            if self.is_attached:
                self.dismiss(result)   # not awaited: the timer runs on this screen
        self.set_timer(self.FLASH, close)


class ConfirmScreen(FlashAnswer, FitsTerminal, PulsingBorder, ModalScreen):
    """Asks before a command runs or a file changes."""

    MOST = 30   # rows of the request shown at once, however tall the terminal

    BINDINGS = [
        Binding("y", "answer('yes')", "Allow"),
        Binding("n", "answer('no')", "Deny"),
        Binding("a", "answer('always')", "Always"),
        Binding("escape", "answer('no')", "Deny", show=False),
        # The request may not all fit: these scroll it, wherever focus is.
        Binding("up", "scroll('up')", show=False),
        Binding("down", "scroll('down')", show=False),
        Binding("pageup", "scroll('page_up')", show=False),
        Binding("pagedown", "scroll('page_down')", show=False),
        Binding("home", "scroll('home')", show=False),
        Binding("end", "scroll('end')", show=False),
    ]

    def __init__(self, name, args, who=None):
        super().__init__()
        self.title_text, self.body = ui.tool_request_parts(name, args)
        self.who = (who[0].upper() + who[1:]) if who else "SuperServe"

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(Text(f"{self.who} wants to {self.title_text}", style="bold yellow"),
                         id="dialog-title")
            with VerticalScroll(id="dialog-body"):
                yield Static(self.body)
            with Horizontal(id="dialog-buttons", classes="buttons"):
                # Text labels: a plain "[y]" would be read as a style tag.
                yield Button(Text("Allow (y)"), id="yes", variant="success")
                yield Button(Text("Deny (n)"), id="no", variant="error")
                yield Button(Text("Always this chat (a)"), id="always", variant="primary")

    def on_mount(self):
        self.query_one("#no", Button).focus()
        self.start_pulse("#dialog")
        self.call_after_refresh(self.fit)

    def _fit_heights(self):
        body = self.query_one("#dialog-body")
        room = self._room(self.query_one("#dialog"), self.query_one("#dialog-title"),
                          self.query_one("#dialog-buttons"))
        self._cap(body, min(self.MOST, room))

    def action_scroll(self, how):
        getattr(self.query_one("#dialog-body"), f"scroll_{how}")(animate=False)

    def on_button_pressed(self, event: Button.Pressed):
        self.answer_with(event.button.id, event.button.id)

    def action_answer(self, answer):
        self.answer_with(answer, answer)


def _rgb(color):
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def _hex(rgb):
    return _hex_of(tuple(max(0, min(255, round(c))) for c in rgb))


@functools.lru_cache(maxsize=4096)
def _hex_of(rgb):
    return "#%02x%02x%02x" % rgb


def _mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _runs(styles, char="━"):
    """A line of `char`s in these colours, neighbours of one colour joined
    into one piece (far fewer pieces to draw)."""
    t = Text()
    for style, same in itertools.groupby(styles):
        t.append(char * sum(1 for _ in same), style=style)
    return t


class BorderEffect:
    """The lines above and below the input box, from accelgen's editor effect.

    Colored by the speed profile. Idle in an accelerated profile, a gradient
    between the profile color and a darker shade scrolls along both lines;
    while SuperServe works, a bright highlight sweeps along them. Idle/working
    and profile changes crossfade over TRANSITION seconds instead of snapping."""

    FRAME = 0.07
    TRANSITION = 0.45
    PERIOD, BAND, PEAK = 26, 10, 0.85              # working sweep
    IDLE_PERIOD, IDLE_SHADE, IDLE_COLS = 40, 0.55, 1.2  # idle gradient
    HIGHLIGHT = (255, 255, 255)
    FLASH, FLASH_COLOR = 1.0, (255, 70, 70)   # after a force stop

    def __init__(self, color, gradient, label=""):
        self.base = self.target = self.start = _rgb(color)
        self.progress = 1.0
        self.idle_amount = self.idle_target = 1.0 if gradient else 0.0
        self.blend = 0.0
        self.count = 0
        self.last = time.monotonic()
        self.label = label
        self.dirty = True
        self.motion = True    # False: one plain colour, no movement
        self.flash_at = None

    def flash(self):
        """Flash red for a moment (after a force stop)."""
        if self.motion:
            self.flash_at = time.monotonic()
            self.dirty = True

    def _flash_amount(self, now):
        if self.flash_at is None:
            return 0.0
        amount = 1 - (now - self.flash_at) / self.FLASH
        if amount <= 0:
            self.flash_at, self.dirty = None, True  # one more frame, back to normal
            return 0.0
        return amount

    def retarget(self, color, gradient, label=""):
        self.start, self.target, self.progress = self.base, _rgb(color), 0.0
        self.idle_target = 1.0 if gradient else 0.0
        self.label = label
        self.dirty = True

    def needs_frame(self, working):
        if not self.motion:
            return self.dirty
        if self.flash_at is not None:
            return True
        settled = (self.progress >= 1 and self.idle_amount == self.idle_target
                   and self.blend == (1.0 if working else 0.0))
        return self.dirty or working or not settled or self.idle_target > 0

    @staticmethod
    def _toward(value, target, step):
        return min(target, value + step) if value < target else max(target, value - step)

    def column(self, i):
        """Color of column i of the top edge in the current frame."""
        idle = self.base
        if self.idle_amount > 0:
            phase = (i - self.count * self.IDLE_COLS) % self.IDLE_PERIOD
            wave = 0.5 - 0.5 * math.cos(phase / self.IDLE_PERIOD * 2 * math.pi)
            idle = _mix(self.base, _mix(self.base, (0, 0, 0), self.IDLE_SHADE),
                        wave * self.idle_amount)
        if self.blend <= 0:
            return idle
        delta = (i - self.count % self.PERIOD) % self.PERIOD
        dist = min(delta, self.PERIOD - delta)
        intensity = max(0.0, 1 - dist / (self.BAND / 2))
        work = _mix(self.base, self.HIGHLIGHT, intensity * self.PEAK)
        return work if self.blend >= 1 else _mix(idle, work, self.blend)

    def frame(self, width, working):
        """Advance one frame: (color, top line Text, bottom line Text). The
        bottom line carries the profile's label at its right end."""
        now = time.monotonic()
        step = (now - self.last) / self.TRANSITION
        self.last = now
        self.count += 1
        if self.progress < 1:
            self.progress = min(1.0, self.progress + step)
            self.base = _mix(self.start, self.target, self.progress)
        self.idle_amount = self._toward(self.idle_amount, self.idle_target, step)
        self.blend = self._toward(self.blend, 1.0 if working else 0.0, step)
        if not self.motion:
            self.progress, self.base = 1.0, self.target
            self.idle_amount = self.blend = 0.0
        self.dirty = False
        flash = self._flash_amount(now)
        color = _hex(_mix(self.base, self.FLASH_COLOR, flash))
        if self.idle_amount > 0 or self.blend > 0 or flash:
            cols = [self.column(i) for i in range(width)]
            styles = [_hex(_mix(c, self.FLASH_COLOR, flash)) for c in cols]
        else:
            styles = [color] * width
        top = _runs(styles)
        label = f" ⚡ {self.label} " if self.label and width > len(self.label) + 8 else ""
        start = max(width - len(label) - 1, 0) if label else width
        bottom = _runs(styles[:start])
        if label:
            bottom.append(label, style=f"bold {color}")
            bottom.append_text(_runs(styles[start + len(label):]))
        return color, top, bottom


class QuestionScreen(FlashAnswer, FitsTerminal, PulsingBorder, ModalScreen):
    """SuperServe asking you something: one tab per question plus a Review
    tab. Pick options with ↑ ↓ and Enter (or 1-9), or type your own answer;
    ← → or Tab move between tabs; the Review tab sends the answers."""

    BINDINGS = [
        Binding("tab", "next_tab", "Next", priority=True, show=False),
        Binding("shift+tab", "prev_tab", "Previous", priority=True, show=False),
        Binding("right", "next_tab", "Next", show=False),
        Binding("left", "prev_tab", "Previous", show=False),
        Binding("escape", "close", "Close", show=False),
    ] + [Binding(str(n), f"pick({n})", show=False) for n in range(1, 10)]

    def __init__(self, questions):
        super().__init__()
        self.questions = questions
        self.selected = [[] for _ in questions]   # chosen labels, in order picked
        self.own = ["" for _ in questions]
        self.page = 0                            # len(questions) = the Review tab

    # -- layout ----------------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(id="qdialog"):
            yield Static(id="qtabs")
            with ContentSwitcher(initial="q0", id="qpages"):
                for i, q in enumerate(self.questions):
                    with Vertical(id=f"q{i}", classes="qpage"):
                        with VerticalScroll(classes="qtext-box"):
                            yield Static(Text(q["question"], style="bold"), classes="qtext")
                        if q["options"]:
                            how = ("Pick any that apply (Enter toggles)" if q["multi"]
                                   else "Pick one")
                            yield Static(Text(how, style="dim"), classes="qhow")
                            yield OptionList(*self._options(i), id=f"opts{i}")
                        yield Input(placeholder="Or type your own answer, then Enter…",
                                    id=f"own{i}")
                with Vertical(id="review", classes="qpage"):
                    yield Static(Text("Review your answers", style="bold"), classes="qtext")
                    with VerticalScroll(id="review-scroll"):
                        yield Static(id="review-body")
                    with Horizontal(id="review-buttons", classes="buttons"):
                        yield Button(Text("Send answers"), id="send", variant="success")
                        yield Button(Text("Cancel"), id="cancel")
            yield Static(Text("↑ ↓ choose · Enter select · 1-9 quick pick · ← → or Tab "
                              "switch tabs · Esc close without answering", style="dim"),
                         id="qhelp")

    HEIGHT = 0.9
    OPTIONS = 16    # rows of options shown at once, however tall the terminal

    def on_mount(self):
        self._show(0)
        self.start_pulse("#qdialog")

    def _fit_heights(self):
        room = self._room(self.query_one("#qdialog"), self.query_one("#qtabs"),
                          self.query_one("#qhelp"))
        if self.page == len(self.questions):
            page = self.query_one("#review")
            scroll = self.query_one("#review-scroll")
            self._cap(scroll, room - sum(_rows(w) for w in page.children if w is not scroll))
            return
        page = self.query_one(f"#q{self.page}")
        text = page.query_one(".qtext-box")
        options = next(iter(page.query(OptionList)), None)
        room -= sum(_rows(w) for w in page.children if w not in (text, options))
        if options is None:
            self._cap(text, room)
            return
        for w in (text, options):
            room -= w.styles.margin.top + w.styles.margin.bottom
        wants = min(self.OPTIONS, options.virtual_size.height + options.styles.gutter.height)
        said = _rows(text.query_one(".qtext"))
        # Both fit: show both whole. Otherwise the options keep two thirds of
        # the room (at least 3 rows of them), and the question scrolls in
        # what's left.
        least = 3 + options.styles.gutter.height
        shown = min(wants, max(least, room - said, room * 2 // 3))
        self._cap(options, shown)
        self._cap(text, room - shown)

    # -- rendering ------------------------------------------------------------
    def _answered(self, i):
        return bool(self.selected[i] or self.own[i].strip())

    def _options(self, i):
        q = self.questions[i]
        opts = []
        for j, opt in enumerate(q["options"]):
            chosen = opt["label"] in self.selected[i]
            if q["multi"]:
                mark = "☑" if chosen else "☐"
            else:
                mark = "●" if chosen else "○"
            t = Text(f"{mark} ", style="green" if chosen else "dim")
            t.append(f"{j + 1}. ", style="cyan")
            t.append(opt["label"], style="bold")
            if opt["description"]:
                t.append("\n      " + opt["description"], style="dim")
            opts.append(Option(t, id=f"o{j}"))
        return opts

    def _refresh_options(self, i):
        if not self.questions[i]["options"]:
            return
        ol = self.query_one(f"#opts{i}", OptionList)
        keep = ol.highlighted
        ol.clear_options()
        ol.add_options(self._options(i))
        ol.highlighted = keep

    def _render_tabs(self):
        t = Text()
        for i, q in enumerate(self.questions):
            mark = "✓ " if self._answered(i) else "□ "
            style = "reverse bold" if i == self.page else ("green" if self._answered(i) else "")
            t.append(f" {mark}{q['header']} ", style=style)
            t.append(" ")
        style = "reverse bold" if self.page == len(self.questions) else "cyan"
        t.append(" Review ", style=style)
        self.query_one("#qtabs", Static).update(t)

    def _render_review(self):
        from . import tools
        table = Table(box=None, padding=(0, 2), show_header=False)
        table.add_column(style="bold", no_wrap=True)
        table.add_column()
        for i, q in enumerate(self.questions):
            ans = tools.answer_text(q, {"selected": self.selected[i], "own": self.own[i]})
            table.add_row(Text(q["header"]),
                          Group(Text(q["question"], style="dim"),
                                Text(ans) if ans else Text("(not answered)", style="yellow")))
        missing = sum(1 for i in range(len(self.questions)) if not self._answered(i))
        note = (Text(f"\n{missing} not answered; SuperServe will use its own judgement there. "
                     "← to go back and answer.", style="yellow") if missing else
                Text("\nEnter sends these answers.", style="dim"))
        self.query_one("#review-body", Static).update(Group(table, note))

    def _show(self, page):
        self.page = max(0, min(page, len(self.questions)))
        switcher = self.query_one("#qpages", ContentSwitcher)
        if self.page == len(self.questions):
            switcher.current = "review"
            self._render_review()
            self.query_one("#send", Button).focus()
        else:
            switcher.current = f"q{self.page}"
            q = self.questions[self.page]
            if q["options"]:
                ol = self.query_one(f"#opts{self.page}", OptionList)
                if ol.highlighted is None:
                    ol.highlighted = 0
                ol.focus()
            else:
                self.query_one(f"#own{self.page}", Input).focus()
        self._render_tabs()
        self.call_after_refresh(self.fit)

    # -- answering ------------------------------------------------------------
    def _choose(self, i, j):
        q = self.questions[i]
        label = q["options"][j]["label"]
        if q["multi"]:
            if label in self.selected[i]:
                self.selected[i].remove(label)
            else:
                self.selected[i].append(label)
            self._refresh_options(i)
            self._render_tabs()
        else:
            self.selected[i] = [label]
            self.own[i] = ""
            self.query_one(f"#own{i}", Input).value = ""
            self._refresh_options(i)
            self._show(i + 1)  # single choice: straight on to the next tab

    def on_option_list_option_selected(self, event: OptionList.OptionSelected):
        i = int(event.option_list.id[4:])
        self._choose(i, event.option_index)

    def on_input_changed(self, event: Input.Changed):
        i = int(event.input.id[3:])
        self.own[i] = event.value
        if event.value.strip() and not self.questions[i]["multi"] and self.selected[i]:
            self.selected[i] = []  # your own words replace a single choice
            self._refresh_options(i)
        self._render_tabs()

    def on_input_submitted(self, event: Input.Submitted):
        i = int(event.input.id[3:])
        if event.value.strip():
            self._show(i + 1)

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "send":
            self.answer_with("send", [{"selected": list(self.selected[i]),
                                       "own": self.own[i].strip()}
                                      for i in range(len(self.questions))])
        else:
            self.answer_with("cancel", None)

    # -- keys ------------------------------------------------------------------
    def _typing(self):
        return isinstance(self.focused, Input)

    def action_next_tab(self):
        self._show(self.page + 1)

    def action_prev_tab(self):
        self._show(self.page - 1)

    def check_action(self, action, parameters):
        # While typing in the answer box, digits are text, not quick picks.
        # (← → are handled by the box itself, so they move the cursor there.)
        if action == "pick" and self._typing():
            return False
        return True

    def action_pick(self, n):
        if self.page >= len(self.questions):
            return
        q = self.questions[self.page]
        if 1 <= n <= len(q["options"]):
            self._choose(self.page, n - 1)

    def action_close(self):
        self.dismiss(None)


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

class SuperServeApp(App):
    TITLE = "SuperServe"
    ENABLE_COMMAND_PALETTE = False

    CSS = """
    Screen { layout: vertical; }
    #topbar { height: 1; background: $boost; padding: 0 1; }
    #main { height: 1fr; }
    #chat { width: 1fr; padding: 0 1; scrollbar-size-vertical: 1; }
    #side { width: 40; border-left: tall $primary-background; padding: 0 1;
            scrollbar-size-vertical: 1; }
    #side.hidden { display: none; }
    .user { margin: 1 0 0 0; }
    .elaborate { margin: 1 0 0 1; }
    .tool { margin: 0 0 0 1; }
    .thinking { margin: 0 0 0 1; }
    .code { margin: 0 0 1 1; padding: 0 1; background: $boost; }
    .note { margin: 0 0 0 1; color: $text-muted; }
    .note.error { color: $error; }
    .note.welcome { margin: 0; color: $text; }
    Markdown { margin: 0 0 0 1; padding: 0; background: transparent; }
    .panel { margin: 1 0 0 0; }
    #composer { height: auto; max-height: 12; }
    #hints { height: auto; color: $text-muted; padding: 0 1; display: none; }
    #hints.shown { display: block; }
    ChatInput { height: auto; max-height: 9; padding: 0 1; background: transparent;
                }
    #edge, #edge-bottom { height: 1; }
    #refs { height: auto; padding: 0 1; color: $text-muted; }
    #refs.empty { display: none; }
    #replying { height: auto; max-height: 4; padding: 0 1; color: $text-muted; }
    #replying.empty { display: none; }
    #below { height: 1; width: 100%; content-align: center middle; }
    #below.empty { display: none; }
    Button.-chosen { tint: white 55%; }
    #statusbar { height: 1; background: $boost; }
    #status-left { width: 1fr; padding: 0 1; }
    #status-right { width: auto; padding: 0 1; }
    #force { width: auto; padding: 0 1; }
    ConfirmScreen { align: center middle; }
    #dialog { width: 90%; max-width: 110; height: auto; max-height: 85%;
              border: thick $warning; background: $surface; padding: 0 1; }
    #dialog-title { margin: 0 0 1 0; }
    #dialog-body { height: auto; max-height: 30; }
    #dialog-buttons { height: auto; margin: 1 0 0 0; align: center middle; }
    #dialog-buttons Button { margin: 0 1; }
    .buttons.-stacked { layout: vertical; }
    .buttons.-stacked Button { width: 100%; margin: 0; text-wrap: nowrap; text-overflow: ellipsis; }
    .-short .buttons { margin: 0; }
    .-short #dialog-title { margin: 0; }
    QuestionScreen { align: center middle; }
    #qdialog { width: 90%; max-width: 100; height: auto; max-height: 90%;
               border: thick $accent; background: $surface; padding: 0 1; }
    #qtabs { height: 1; margin: 0 0 1 0; }
    #qpages { height: auto; }
    .qpage { height: auto; }
    .qtext { margin: 0 0 1 0; }
    .qtext-box { height: auto; margin: 0 0 1 0; }
    .qtext-box .qtext { margin: 0; }
    #review-scroll { height: auto; }
    .-short #qtabs { margin: 0; }
    .-short #qhelp { display: none; }
    .-short .qtext-box, .-short #qdialog OptionList { margin: 0; }
    .qhow { margin: 0; }
    #qdialog OptionList { height: auto; max-height: 16; margin: 0 0 1 0; }
    #qdialog Input { margin: 0 0 1 0; }
    #review-buttons { height: auto; margin: 1 0 0 0; align: center middle; }
    #review-buttons Button { margin: 0 1; }
    #qhelp { margin: 0; }

    /* Transparent: paint no backgrounds, so the terminal's own (often
       see-through) background shows. Dialogs keep theirs to stay readable. */
    App.-transparent Screen { background: ansi_default; }
    App.-transparent #topbar, App.-transparent #statusbar { background: transparent; }
    App.-transparent .code { background: transparent; border-left: tall $primary 60%;
                             padding: 0 1 0 0; }
    App.-transparent ChatInput .text-area--cursor-line { background: transparent; }
    App.-transparent MarkdownFence { background: transparent; }
    App.-transparent * { scrollbar-background: ansi_default;
                         scrollbar-background-hover: ansi_default;
                         scrollbar-background-active: ansi_default;
                         scrollbar-corner-color: ansi_default; }
    """

    BINDINGS = [
        Binding("escape", "stop", "Stop", priority=True, show=False),
        Binding("ctrl+k", "force_stop", "Force stop", priority=True, show=False),
        Binding("ctrl+c", "copy_or_stop", "Copy / stop", priority=True, show=False),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("ctrl+d", "quit_if_empty", "Quit", show=False),
        Binding("ctrl+b", "toggle_panel", "Panel"),
        Binding("ctrl+t", "toggle_auto", "Auto-approve"),
        Binding("ctrl+l", "new_chat", "New chat"),
        Binding("ctrl+r", "add_reference", "Reference", priority=True),
        Binding("ctrl+g", "cycle_profile", "Speed profile"),
    ]

    def __init__(self, model, host=chat.DEFAULT_HOST, auto_approve=False, resume=None,
                 system=None):
        super().__init__()
        self.confirm = TuiConfirm(self, auto_approve)
        self.session = chat.ChatSession(model, host, system=system, confirm=self.confirm,
                                        ask=TuiAsk(self))
        self.resume = resume
        if resume:
            self.session.load(resume)
        self.events = collections.deque()
        self._transparent(bool(config.get("transparent")))
        self.cancel = None
        self.running = False
        self.state, self.state_label, self.state_since = "idle", "", time.monotonic()
        self.live_tokens, self.live_seconds = 0, 0.0
        self.current_md = None
        self.current_code = None   # the CodeBlock being written into
        self.current_source = None  # {"text": ...} of the reply part being written
        self.replying_to = None    # text the next message replies to
        self._pending_text = ""    # reply text held until its line is complete
        self._line_start = True
        self.thinking = None  # the Thinking block in the chat, while the model works
        self.tool_lines = []
        self.last_stats = {}
        self.runtime = None
        self.load_seconds = None
        self.session_tokens = 0
        self.activity = []          # (icon, style, text)
        self.files_read, self.files_changed = [], []
        self.started = datetime.now()
        self.history = config.load_input_history()
        self._draining = False
        self.closing = False  # set on exit, so a waiting agent thread lets go
        active = accel.is_active(self.session.profile)
        self.border = BorderEffect(accel.profile(self.session.profile)["color"], active,
                                   self.session.profile if active else "")
        self.helpers = {}           # index -> [agent, state] for the running accelgen call
        self.verb = title.pick_verb()  # "(Fiddling) superserve" in the terminal's title
        self._tweens = {}           # key -> [from, to, started]: numbers rolling to new values
        self._rolling = False       # something drawn this frame is still rolling
        self.mem_tight = None       # share of memory used, while it's getting short
        self._mem_checked = 0.0
        self.ctx_pulse_at = None    # when the context got squeezed
        self._born = None
        self.fading = {}            # widget -> when it appeared, while it fades in
        self._side = None           # the side panel, once mounted
        self._settle = False        # panels were repainted without a layout
        self._caret = None          # the block showing the reply's caret
        self._caret_at = 0.0        # when the reply last wrote (the caret blinks after)
        self._title_n = 0           # spinner frame in the terminal's title
        self.unseen = False         # new output below while you're scrolled up
        self.file_flash = {}        # path -> when the Files panel got it
        self.files_created = set()  # files SuperServe made (not ones it changed)
        self.ref_glow = None        # (index, when) of a reference just added
        self._set_motion(bool(config.get("animations")))

    # -- layout ------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static(id="topbar")
        with Horizontal(id="main"):
            yield VerticalScroll(id="chat")
            with VerticalScroll(id="side"):
                yield Static(classes="panel", id="p-model")
                yield Static(classes="panel", id="p-speed")
                yield Static(classes="panel", id="p-context")
                yield Static(classes="panel", id="p-session")
                yield Static(classes="panel", id="p-activity")
                yield Static(classes="panel", id="p-files")
        with Vertical(id="composer"):
            yield JumpDown(id="below", classes="empty")
            yield Static(id="replying", classes="empty")
            yield Static(id="refs")
            yield Static(id="hints")
            yield Static(id="edge")
            yield ChatInput(self.history, id="input")
            yield Static(id="edge-bottom")
        with Horizontal(id="statusbar"):
            yield Static(id="status-left")
            yield Static(id="force")
            yield Static(id="status-right")

    def _w(self, name):
        """A widget of the main screen, found once. (query_one looks at the
        screen in front, which may be a dialog when a timer fires.) While the
        app starts or shuts down it may not be there: then a stand-in whose
        update() does nothing."""
        cache = self.__dict__.setdefault("_widgets", {})
        if name not in cache:
            try:
                cache[name] = self.screen_stack[0].query_one(f"#{name}", Static)
            except Exception:
                return _NoWidget()
        return cache[name]

    def on_mount(self):
        # The terminal belongs to Textual now: titles go out through it.
        title.current().writer = lambda text: self._driver and self._driver.write(text)
        self.chat_log = self.query_one("#chat", VerticalScroll)
        self._side = self.query_one("#side")
        self.chat_log.anchor()
        self.input = self.query_one("#input", ChatInput)
        self.input.focus()
        if self.size.width < 100:
            self.query_one("#side").add_class("hidden")
        self.chat_log.mount(Note(self._welcome(), "welcome"))
        self._show_references()
        if self.resume:
            self._render_history(self.session.history)
        self.set_interval(0.05, self._drain)
        self.set_interval(BorderEffect.FRAME, self._frame)
        self._born = time.monotonic()
        self.set_interval(0.25, self._tick)
        self.set_interval(3, self.poll_runtime)
        self.poll_runtime()
        self.refresh_details()

    def _welcome(self):
        t = Text()
        t.append("✦ SuperServe", style="bold cyan")
        t.append("  local coding agent\n", style="dim")
        t.append("Ask about the code in this folder, or ask it to change something. ", style="dim")
        t.append("It asks before running commands or changing files.\n", style="dim")
        t.append("/help", style="bold")
        t.append(" for commands and keys", style="dim")
        if self.resume:
            t.append(f"\nresumed: {self.resume.get('title', '')}", style="cyan")
        return t

    # -- state shown in the status bar ----------------------------------------
    def set_state(self, state, label=""):
        if state != self.state or label != self.state_label:
            self.state, self.state_label = state, label
            self.state_since = time.monotonic()
        self._update_title()

    # The terminal tab's title: "⠹ (Fiddling) superserve" with a spinner, so
    # you can see from another tab that it's still going; "● (Needs you)"
    # blinks once a second.
    TITLE_SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def _update_title(self):
        if self.state in ("confirm", "question"):
            status, frames = title.NEEDS_YOU, "●●○○"
        elif self._spinning_up():
            status, frames = "Spinning up", SPIN_UP
        elif self.state in ("wait", "stream"):
            status, frames = self.verb, self.TITLE_SPIN
        else:
            status, frames = None, ""
        mark = frames[self._title_n % len(frames)] if frames and self.motion else None
        title.current().set(status, mark)

    def _tick(self):
        self._thinking_tick()
        self._title_n += 1   # the timer runs 4 times a second
        self._update_title()
        left = Text()
        elapsed = time.monotonic() - self.state_since
        spin = self._spin()
        self._check_memory()
        if self.state == "wait" and self.state_label == chat.SPINNING_UP:
            up = self._spin(SPIN_UP, 8)
            left.append(f"{up} spinning up ", style=f"bold {SPIN_UP_COLOR}")
            left.append(self.session.model, style=SPIN_UP_COLOR)
            left.append(f" {ui.fmt_seconds(elapsed)}", style=SPIN_UP_COLOR)
            left.append(f" · took {ui.fmt_seconds(self.load_seconds)} last time"
                        if self.load_seconds else " · loading it into memory", style="dim")
        elif self.state == "wait":
            left.append(f"{spin} {self.state_label} {ui.fmt_seconds(elapsed)}", style="yellow")
        elif self.state == "stream":
            tps = self.live_tokens / self.live_seconds if self.live_seconds > 0.3 else 0
            left.append(f"{spin} writing", style="green")
            left.append(f" · {tps:.1f} tok/s · {self.live_tokens} tokens", style="dim")
        elif self.state == "confirm":
            left.append("waiting for your answer", style="yellow")
        elif self.state == "question":
            left.append("SuperServe has a question for you", style="cyan")
        else:
            left.append("ready", style="green")
            if self.last_stats.get("seconds"):
                s = self.last_stats
                left.append(f" · last reply {ui.fmt_seconds(s['seconds'])}", style="dim")
                if s.get("tokens_per_second"):
                    left.append(f" · {s['tokens_per_second']:.1f} tok/s", style="dim")
        _paint(self._w("status-left"), left, layout=False)  # one line, fills its space
        self._paint_status_right()

    def _paint_status_right(self):
        right = Text()
        if self.mem_tight is not None:
            glow = _level(_pulse(time.monotonic(), 1.2)) if self.motion else 1.0
            right.append(f"▲ memory {self.mem_tight:.0%}",
                         style=f"bold {_hex(_mix((120, 40, 40), (255, 85, 85), glow))}")
            right.append("  ")
        bar = self._ctx_bar(8)
        if bar is not None:
            right.append("context ", style="dim")
            right.append_text(bar)
            right.append("  ")
        if self.confirm.state["allow_all"]:
            # Commands run without asking: a slow amber pulse that doesn't
            # let you forget it.
            glow = _level(_pulse(time.monotonic(), self.AUTO_PULSE)) if self.motion else 1.0
            right.append("⚠ auto-approve",
                         style=f"bold {_hex(_mix((110, 80, 20), (255, 200, 60), glow))}")
            right.append("  ")
        if self.session.unlimited:
            right.append("no limits ", style="yellow")
        hint = "Esc stop  ^K force" if self.running else "^B panel  ^Q quit"
        if self.running != getattr(self, "_force_shown", None):  # only when it changes
            self._force_shown = self.running
            self._w("force").update(Text("■ force stop", style="bold white on dark_red")
                                    if self.running else "")
        right.append(hint, style="dim")
        _paint(self._w("status-right"), right)

    # -- details: top bar and side panel ---------------------------------------
    # The word in the top bar, "(Fiddling) SuperServe", fades in and out.
    PULSE = 1.6                   # seconds for one fade out and back in
    WORD_COLORS = {"work": (95, 215, 255), "you": (255, 200, 60), "up": (199, 146, 234)}
    DIM = (70, 70, 80)

    def _top_word(self):
        """("Fiddling", "work"), ("Needs you", "you"), or None when idle."""
        if self.state in ("confirm", "question"):
            return title.NEEDS_YOU, "you"
        if self.state == "wait" and self.state_label == chat.SPINNING_UP:
            return "Spinning up", "up"
        if self.running:
            return self.verb, "work"
        return None

    @classmethod
    def word_color(cls, kind, now):
        """The word's colour at a moment: a smooth fade between dim and bright."""
        phase = (math.sin(2 * math.pi * now / cls.PULSE) + 1) / 2   # 0..1
        amount = 0.3 + 0.7 * phase
        bright = cls.WORD_COLORS[kind]
        r, g, b = (round(d + (c - d) * amount) for c, d in zip(bright, cls.DIM))
        return f"#{r:02x}{g:02x}{b:02x}"

    INTRO = 0.9   # seconds of the title's shimmer at start

    def _intro(self):
        """How far through the title's opening shimmer (0..1), or None."""
        if not self.motion or self._born is None:
            return None
        p = (time.monotonic() - self._born) / self.INTRO
        return p if p < 1 else None

    def _paint_word(self, still=False):
        word = self._top_word()
        still = still or not self.motion
        key = (word, not still and self._intro() is not None)
        last = getattr(self, "_word_key", (None, False))
        if key == last and (still or key == (None, False)):
            return  # nothing moves (an unchanged word doesn't pulse when still)
        self._word_key = key
        _paint(self._w("topbar"), self._top_text(still))

    def _top_text(self, still=False):
        top = Text()
        top.append("✦ ", style="bold cyan")
        word = self._top_word()
        if word is not None:
            text, kind = word
            color = (self.word_color(kind, time.monotonic()) if self.motion and not still
                     else _hex(self.WORD_COLORS[kind]))
            top.append(f"({text}) ", style=f"bold {color}")
        intro = None if still else self._intro()
        if intro is None:
            top.append("SuperServe", style="bold cyan")
        else:  # a light sweeps across the name at start
            pos = intro * (len("SuperServe") + 6) - 3
            for i, ch in enumerate("SuperServe"):
                lit = max(0.0, 1 - abs(i - pos) / 2.5)
                top.append(ch, style=f"bold {_hex(_mix((95, 215, 255), (255, 255, 255), lit))}"
                           if lit else "bold cyan")
        top.append("   ")
        top.append(self.session.model, style="bold")
        if accel.is_active(self.session.profile):
            prof = accel.profile(self.session.profile)
            top.append(f"   ⚡ {self.session.profile}", style=f"bold {prof['color']}")
            top.append(f" helpers on {accel.helper_model()}", style="dim")
        top.append("   " + ui.short_path(self.session.cwd), style="dim")
        return top

    def refresh_details(self):
        self._w("topbar").update(self._top_text())
        self._w("p-model").update(self._panel_model())
        self._w("p-speed").update(self._panel_speed())
        self._w("p-context").update(self._panel_context())
        self._w("p-session").update(self._panel_session())
        self._w("p-activity").update(self._panel_activity())
        self._w("p-files").update(self._panel_files())

    @staticmethod
    def _section(title, rows):
        table = Table.grid(padding=(0, 1))
        table.add_column(style="dim", no_wrap=True)
        table.add_column(overflow="fold")
        for k, v in rows:
            table.add_row(k, v)
        return Group(Text(title.upper(), style="bold cyan"), table)

    def _panel_model(self):
        r = self.runtime
        rows = [("name", Text(self.session.model, style="bold"))]
        if r:
            if r.get("params"):
                rows.append(("size", f"{r['params']} · {r.get('quant') or ''}".strip(" ·")))
            gpu = self._roll("gpu", r["gpu_share"])
            on_gpu = round(gpu * 12)
            if self._spinning_up() and self.motion:
                bar = self._shimmer([self.GPU_RGB] * on_gpu + [self.CPU_RGB] * (12 - on_gpu))
            else:
                bar = Text("█" * on_gpu, style="green")
                bar.append("█" * (12 - on_gpu), style="blue")
            rows.append(("runs on", bar))
            rows.append(("", Text.assemble((f"GPU {gpu:.0%}", "green"), " · ",
                                           (f"CPU {1 - gpu:.0%}", "blue"))))
            rows.append(("memory", f"{ui.fmt_bytes(self._roll('mem', r['size']))}"
                                   f"  ({ui.fmt_bytes(self._roll('vram', r['vram']))} on GPU)"))
            if r.get("context_length"):
                rows.append(("window", f"{r['context_length']:,} tokens"))
            if r.get("expires_at"):
                rows.append(("unloads", _until(r["expires_at"])))
        elif providers.is_cloud(self.session.model):
            provider = providers.split(self.session.model)[0]
            rows.append(("runs on", Text(f"{providers.label(provider)} (cloud)", style="cyan")))
            if not providers.usable(provider):
                rows.append(("", Text(f"no key: superserve keys set {provider}", style="red")))
        elif self._spinning_up():
            rows.append(("status", Text("spinning up: loading into memory",
                                        style=SPIN_UP_COLOR)))
            dim = _mix(_rgb(SPIN_UP_COLOR), (0, 0, 0), 0.55)
            rows.append(("", self._shimmer([dim] * 12, "▰")))
        else:
            rows.append(("status", Text("not loaded (loads on first message)", style="dim")))
        return self._section("Model", rows)

    GPU_RGB, CPU_RGB = (95, 215, 135), (95, 135, 215)

    def _shimmer(self, colors, char="█"):
        """A bar of `char`s in these colours with a light sweeping along it
        (while a model spins up)."""
        pos = (time.monotonic() * 14) % (len(colors) + 8) - 4 if self.motion else None
        t = Text()
        for i, rgb in enumerate(colors):
            lit = max(0.0, 1 - abs(i - pos) / 3) if pos is not None else 0.0
            t.append(char, style=_hex(_mix(rgb, (255, 255, 255), 0.65 * lit)))
        return t

    def _panel_speed(self):
        s = self.last_stats
        if not s.get("seconds"):
            return self._section("Speed", [("", Text("after the first reply", style="dim"))])
        rows = [("reply", ui.fmt_seconds(s["seconds"]))]
        if s.get("first_token") is not None:
            rows.append(("1st token", ui.fmt_seconds(s["first_token"])))
        if s.get("tokens_per_second"):
            rows.append(("writing", f"{self._roll('tps', s['tokens_per_second']):.1f} tok/s"))
        if s.get("prompt_per_second"):
            rows.append(("reading", f"{self._roll('pps', s['prompt_per_second']):.0f} tok/s"))
        if s.get("completion_tokens"):
            rows.append(("tokens out", f"{round(self._roll('out', s['completion_tokens'])):,}"))
        if self.load_seconds:
            rows.append(("model load", ui.fmt_seconds(self.load_seconds)))
        if self.session_tokens:
            rows.append(("this chat",
                         f"{round(self._roll('chat', self.session_tokens)):,} tokens written"))
        return self._section("Speed", rows)

    def _panel_context(self):
        used = self.last_stats.get("context_tokens")
        window = (self.runtime or {}).get("context_length")
        if not used or not window:
            return self._section("Context", [("", Text("after the first reply", style="dim"))])
        rows = [("used", self._ctx_bar(12)),
                ("", f"{round(self._roll('ctx_used', used)):,} of {window:,} tokens")]
        level = ui.context_level(used, window)
        if level == "full":
            rows.append(("", Text("Full: the oldest messages are being cut off. "
                                  "Ctrl+L starts a fresh chat.", style="red")))
        elif level == "warn":
            rows.append(("", Text("Getting full. Older messages will soon be cut off.",
                                  style="yellow")))
        return self._section("Context", rows)

    def _panel_session(self):
        turns = sum(1 for m in self.session.history if m.get("role") == "user")
        approve = (Text("on (Ctrl+T)", style="yellow") if self.confirm.state["allow_all"]
                   else Text("asks first (Ctrl+T)"))
        return self._section("Session", [
            ("id", self.session.id),
            ("started", self.started.strftime("%H:%M")),
            ("messages", str(turns)),
            ("approvals", approve),
            ("speed", Text(self.session.profile + " (Ctrl+G)",
                           style=accel.profile(self.session.profile)["color"])),
        ])

    def _panel_activity(self):
        if not self.activity:
            return self._section("Activity", [("", Text("no tool use yet", style="dim"))])
        rows = [(Text(icon, style=style), Text(text, overflow="ellipsis"))
                for icon, style, text in self.activity[-12:]]
        return self._section(f"Activity ({len(self.activity)})", rows)

    def _panel_files(self):
        if not self.files_read and not self.files_changed:
            return self._section("Files", [("", Text("none touched yet", style="dim"))])
        rows = []
        for path in self.files_changed[-8:]:
            kind = "created" if path in self.files_created else "changed"
            rows.append((Text(kind, style=self.FILE_KINDS[kind][0]),
                         self._file_path(path, kind)))
        for path in self.files_read[-8:]:
            rows.append(("read", self._file_path(path, "read")))
        return self._section("Files", rows)

    FILE_FLASH = 1.2   # seconds a file just touched glows in the Files panel
    FILE_KINDS = {"created": ("green", (95, 215, 135)), "changed": ("yellow", (255, 200, 60)),
                  "read": ("", (95, 215, 255))}

    def _file_path(self, path, kind):
        """A path in the Files panel, glowing in its kind's colour for a moment
        after the last tool call touched it."""
        shown = self._show_path(path)
        began = self.file_flash.get(path)
        if began is None:
            return shown
        amount = 1 - (time.monotonic() - began) / self.FILE_FLASH
        if amount <= 0:
            return shown
        return Text(shown, style=f"bold {_hex(_mix(self._fg(), self.FILE_KINDS[kind][1], _ease(amount)))}")

    def _fg(self):
        """The theme's text colour, as (r, g, b): glows fade into it."""
        try:
            c = Color.parse(self.get_css_variables()["foreground"])
            return (c.r, c.g, c.b)
        except Exception:
            return (224, 224, 224)

    # -- things that move ---------------------------------------------------------
    ROLL = 0.6      # seconds for a number to roll to its new value
    AUTO_PULSE = 2.0  # seconds for one pulse of the auto-approve badge
    CARET_BLINK = 0.5  # seconds on, then off, once the reply pauses
    BELOW_PULSE = 1.6  # seconds for one pulse of "new output below"
    REF_GLOW = 1.2   # seconds a new reference glows
    SQUEEZE = 1.2   # seconds the context bar pulses after the chat is squeezed
    CTX_STOPS = ((0.0, (95, 215, 135)), (0.6, (95, 215, 135)), (0.8, (255, 200, 60)),
                 (0.95, (255, 95, 95)), (1.0, (255, 95, 95)))
    MEM_EVERY = 1.0

    def _spin(self, frames=SPINNER, rate=10):
        if not self.motion:
            return STILL
        return frames[int(time.monotonic() * rate) % len(frames)]

    def _roll(self, key, target):
        """The value to show for a number that rolls to new values. The first
        value shows as it is."""
        if not self.motion:
            return target
        now = time.monotonic()
        tween = self._tweens.get(key)
        if tween is None:
            self._tweens[key] = [target, target, now - self.ROLL]
            return target
        if target != tween[1]:
            tween[:] = [self._tween_value(tween, now), target, now]
        progress = min(1.0, (now - tween[2]) / self.ROLL)
        if progress < 1:
            self._rolling = True
        return self._tween_value(tween, now)

    def _tween_value(self, tween, now):
        start, end, began = tween
        return start + (end - start) * _ease(min(1.0, (now - began) / self.ROLL))

    @classmethod
    def ctx_color(cls, share):
        """Green, then yellow, then red as the context fills, blending between."""
        for (a, ca), (b, cb) in zip(cls.CTX_STOPS, cls.CTX_STOPS[1:]):
            if share <= b:
                return _mix(ca, cb, (share - a) / (b - a))
        return cls.CTX_STOPS[-1][1]

    def _ctx_bar(self, width):
        used = self.last_stats.get("context_tokens")
        window = (self.runtime or {}).get("context_length")
        if not used or not window:
            return None
        shown = self._roll("context", min(used / window, 1.0))
        color = self.ctx_color(shown)
        if self.ctx_pulse_at is not None:
            age = time.monotonic() - self.ctx_pulse_at
            if age < self.SQUEEZE and self.motion:
                blink = 0.5 - 0.5 * math.cos(2 * math.pi * age / 0.4)
                color = _mix(color, (255, 255, 255), 0.75 * blink * (1 - age / self.SQUEEZE))
                self._rolling = True
            else:
                self.ctx_pulse_at = None
        filled = round(shown * width)
        style = _hex(color)
        t = Text("▰" * filled, style=style)
        t.append("▱" * (width - filled), style="dim")
        t.append(f" {shown:.0%}", style=style)
        return t

    def _context_moved(self, before, after):
        """Pulse the context bar when the chat was squeezed to fit, or just
        got full."""
        window = (self.runtime or {}).get("context_length")
        if not (before and after and window):
            return
        squeezed = after < before * 0.85 and before / window > 0.75
        newly_full = (ui.context_level(after, window) == "full"
                      and ui.context_level(before, window) != "full")
        if squeezed or newly_full:
            self.ctx_pulse_at = time.monotonic()

    def _check_memory(self):
        now = time.monotonic()
        if now - self._mem_checked < self.MEM_EVERY:
            return
        self._mem_checked = now
        if not memory.is_local(self.session.host):
            self.mem_tight = None
            return
        info = memory.meminfo()
        self.mem_tight = memory.used_share(info) if memory.tight(info) else None

    def _spinning_up(self):
        return self.state == "wait" and self.state_label == chat.SPINNING_UP

    def _tool_running(self):
        return self.state == "wait" and self.state_label.startswith(("running ", "helpers"))

    def _frame(self):
        """One timer for everything that moves, drawn together: one screen
        update a frame instead of one per moving part."""
        if len(self.screen_stack) > 1:
            # A dialog is open: anything that changes behind it makes Textual
            # redraw the whole screen, so the background holds still (the
            # dialog's own border keeps pulsing). A new word still shows.
            self._paint_word(still=True)
            return
        with self.batch_update():
            self._paint_border()
            self._paint_word()
            self._motion()

    def _motion(self):
        """Each frame: redraw only what is moving right now."""
        if self.fading:
            now = time.monotonic()
            for widget, began in list(self.fading.items()):
                if not widget.fade_step(began, now):
                    del self.fading[widget]
        for line in self.tool_lines[-4:]:
            if line.finished_at is not None:
                line.draw()
        if self.tool_lines and not self.tool_lines[-1].done:
            running = self._tool_running()
            self.tool_lines[-1].tick(running, self._spin() if running else None)
        self._blink_caret()
        if self.unseen:
            if not self._scrolled_up():
                self._show_unseen(False)
            elif self.motion:
                self._paint_unseen()
        if self.ref_glow is not None:
            self._show_references()
        side = self._side is not None and not self._side.has_class("hidden")
        if self.file_flash:
            now = time.monotonic()
            self.file_flash = {p: t for p, t in self.file_flash.items()
                               if now - t < self.FILE_FLASH}
            if side:  # the last frame (nothing glowing) puts the colours back
                self._w("p-files").update(self._panel_files(), layout=False)
        # In-between frames repaint only; a layout follows once things settle.
        if side and self.motion and self._spinning_up():
            self._w("p-model").update(self._panel_model(), layout=False)
            self._settle = True
        if self._rolling:
            self._rolling = False
            if side:
                self._w("p-model").update(self._panel_model(), layout=False)
                self._w("p-speed").update(self._panel_speed(), layout=False)
                self._w("p-context").update(self._panel_context(), layout=False)
                self._settle = True
            self._paint_status_right()
        elif self._settle and not self._spinning_up():
            self._settle = False
            self.refresh_details()
        elif (self.mem_tight is not None or self.confirm.state["allow_all"]) and self.motion:
            self._paint_status_right()   # unchanged glow levels aren't resent

    # -- the reply's caret --------------------------------------------------------
    def _place_caret(self):
        """Put the caret after the last thing the reply wrote: solid while it
        writes, blinking once it pauses."""
        target = self.current_code
        if target is None and self.current_md is not None:
            leaf = self.current_md
            while leaf.children:
                leaf = leaf.children[-1]
            if isinstance(leaf, CaretBlock) and leaf.name in ("paragraph_open", "heading_open"):
                target = leaf
        if target is not self._caret:
            self._hide_caret()
            self._caret = target
        self._caret_at = time.monotonic()
        if target is not None:
            target.show_caret(True)

    def _hide_caret(self):
        block, self._caret = self._caret, None
        if block is not None:
            block.show_caret(None)

    def _blink_caret(self):
        if self._caret is None:
            return
        on = (not self.motion
              or int((time.monotonic() - self._caret_at) / self.CARET_BLINK) % 2 == 0)
        self._caret.show_caret(on, layout=False)

    # -- "new output below" ---------------------------------------------------
    def _scrolled_up(self):
        log = self.chat_log
        if log.is_anchored:  # following the end until you scroll away
            return bool(getattr(log, "_anchor_released", False))
        return log.max_scroll_y - log.scroll_y > 1

    def _show_unseen(self, on):
        if on == self.unseen:
            return
        self.unseen = on
        self._w("below").set_class(not on, "empty")
        if on:
            self._paint_unseen()

    def _paint_unseen(self):
        glow = _level(_pulse(time.monotonic(), self.BELOW_PULSE)) if self.motion else 1.0
        t = Text("↓ new output below · click to jump",
                 style=f"bold {_hex(_mix((40, 90, 110), (95, 215, 255), glow))}")
        _paint(self._w("below"), t)

    def jump_to_end(self):
        self.chat_log.scroll_end(animate=False)
        self.chat_log.anchor()
        self._show_unseen(False)

    def _set_motion(self, on):
        self.motion = on
        self.border.motion = on
        self.border.dirty = True
        self.animation_level = constants.TEXTUAL_ANIMATIONS if on else "none"
        self._tweens.clear()
        if not on:
            for widget in getattr(self, "fading", {}):
                widget.styles.text_opacity = 1.0
            self.fading = {}

    def animations(self, args):
        """/animations [on|off]: switch them (saved for next time)."""
        on = ui.on_off(args, self.motion)
        if on is None:
            return "  [dim]/animations on, /animations off, or /animations to switch[/]"
        self._set_motion(on)
        try:
            config.set_value("animations", "true" if on else "false")
        except OSError:
            pass
        self.refresh_details()
        return ("  animations on" if on else "  animations off: nothing moves or fades "
                "[dim](/animations on to go back)[/]")

    def _show_path(self, path):
        """Relative to the chat's folder when inside it, else with ~."""
        try:
            rel = os.path.relpath(path, self.session.cwd)
        except ValueError:
            rel = None
        if rel and not rel.startswith(".."):
            return rel
        return ui.short_path(path)

    @work(thread=True, exclusive=True, group="runtime")
    def poll_runtime(self):
        runtime = chat.model_runtime(self.session.host, self.session.model)
        self.call_from_thread(self._set_runtime, runtime)

    def _set_runtime(self, runtime):
        self.runtime = runtime
        self.refresh_details()

    # -- events from the agent thread ---------------------------------------------
    SHOWN_EVENTS = {"text", "reasoning", "tool_call", "tool_result", "declined", "note",
                    "helper"}

    async def _drain(self):
        if self._draining or not self.events:
            return
        self._draining = True
        up = self._scrolled_up()
        try:
            while self.events:
                event = self.events.popleft()
                kind = event[0]
                if up and kind in self.SHOWN_EVENTS:
                    self._show_unseen(True)
                if kind == "reasoning":
                    parts = [event[1]]
                    while self.events and self.events[0][0] == "reasoning":
                        parts.append(self.events.popleft()[1])
                    self._show_thinking(force=True).add("".join(parts))
                    self.thinking.draw(self._spin())
                    continue
                if kind in ("tool_call", "note", "helper", "end"):
                    self._end_thinking()
                    await self._end_reply_text()
                if kind == "end":
                    continue
                if kind == "text":
                    parts = [event[1]]
                    while self.events and self.events[0][0] == "text":
                        parts.append(self.events.popleft()[1])
                    await self._append_text("".join(parts))
                elif kind == "drop_tail":
                    await self._drop_tail(event[1])
                elif kind == "tool_call":
                    self.current_md = None
                    line = ToolLine(event[1], event[2])
                    self.tool_lines.append(line)
                    await self.chat_log.mount(line)
                    self._record_activity(event[1], event[2])
                elif kind == "tool_result":
                    _, name, ok, output = event
                    summary, style = _result_summary(name, ok, output)
                    if self.tool_lines:
                        self.tool_lines[-1].set_result(summary, style, flash=self.motion)
                    self._finish_activity("✓" if style == "dim" else "✗",
                                          "green" if style == "dim" else "red")
                elif kind == "declined":
                    if self.tool_lines:
                        self.tool_lines[-1].set_result("declined", "yellow", flash=self.motion)
                    self._finish_activity("⊘", "yellow")
                elif kind == "confirm":
                    _, name, args, holder = event
                    self.set_state("confirm")

                    def answered(answer, holder=holder, name=name):
                        holder["answer"] = answer
                        holder["done"].set()
                        self.set_state("wait", f"running {name}")
                    self.push_screen(ConfirmScreen(name, args, holder.get("who")), answered)
                elif kind == "ask":
                    _, questions, holder = event
                    self.set_state("question")

                    def answered_q(answers, holder=holder):
                        holder["answer"] = answers
                        holder["done"].set()
                        self.set_state("wait", "thinking")
                    self.push_screen(QuestionScreen(questions), answered_q)
                elif kind == "helper":
                    await self._helper_event(event[1], event[2])
                elif kind == "stats":
                    self._context_moved(self.last_stats.get("context_tokens"),
                                        event[1].get("context_tokens"))
                    self.last_stats = event[1]
                    self.refresh_details()
                elif kind == "note":
                    self.current_md = None
                    if "context window" in str(event[1]):
                        self.ctx_pulse_at = time.monotonic()  # the chat was squeezed
                    # Plain text in its own colour: an error message can hold
                    # brackets that markup would eat (or choke on).
                    await self.chat_log.mount(Note(Text(str(event[1]), style=event[2] or ""),
                                                   "info"))
        finally:
            self._draining = False

    async def _helper_event(self, kind, data):
        line = ui.helper_line(kind, data)
        if kind == "start":
            self.helpers[data["index"]] = [data["agent"], "running"]
        elif kind == "done":
            self.helpers[data["index"]] = [data["agent"],
                                           "done" if data.get("ok") else "failed"]
            icon = "◆" if data.get("ok") else ("⊘" if data.get("aborted") else "✗")
            style = "green" if data.get("ok") else ("yellow" if data.get("aborted") else "red")
            self.activity.append((icon, style, f"helper {data['index']} {data['agent']}"))
        elif kind == "tool":
            self.activity.append(("·", "dim", f"  {data['index']} {data['name']} "
                                  f"{ui._summarize_args(data['name'], data.get('args') or {})}"))
        if self.helpers:
            done = sum(1 for _, st in self.helpers.values() if st != "running")
            self.set_state("wait", f"helpers working · {done}/{len(self.helpers)} done")
        if line is not None:
            self.current_md = None
            note = Note(line, "info")
            note.add_class("helper")
            await self.chat_log.mount(note)
        self.refresh_details()

    def _paint_border(self):
        width = self._w("edge").size.width or self.input.size.width
        if width != getattr(self, "_edge_width", None):
            # The window or the side panel changed size: the line must follow.
            self._edge_width = width
            self.border.dirty = True
        if not self.border.needs_frame(self.running):
            return
        color, top, bottom = self.border.frame(width, self.running)
        _paint(self._w("edge"), top, layout=False)        # always one line high
        _paint(self._w("edge-bottom"), bottom, layout=False)

    def _profile_changed(self):
        prof = accel.profile(self.session.profile)
        self.border.retarget(prof["color"], accel.is_active(self.session.profile),
                             self.session.profile if accel.is_active(self.session.profile) else "")
        self.refresh_details()

    # -- the thinking block in the chat ----------------------------------------
    THINKING_LABELS = ("thinking", chat.SPINNING_UP, "preparing a tool call")
    THINKING_DELAY = 0.4  # seconds before the block appears, so quick steps don't flicker

    def _show_thinking(self, force=False):
        """The live thinking block, added to the chat if it isn't there yet."""
        if self.thinking is None:
            if not force and time.monotonic() - self.state_since < self.THINKING_DELAY:
                return None
            self.thinking = Thinking(self.state_label if self.state == "wait" else "thinking")
            self.thinking.started = min(self.state_since, time.monotonic())
            self.current_md = None  # text after it goes below it
            self.chat_log.mount(self.thinking)
        return self.thinking

    def _end_thinking(self):
        """Close the block: keep it as "thought for Ns" if there was reasoning
        to read, otherwise remove it."""
        block, self.thinking = self.thinking, None
        if block is None:
            return
        if block.reason.strip():
            block.finish()
        else:
            block.remove()

    def _thinking_tick(self):
        busy = self.state == "wait" and self.state_label in self.THINKING_LABELS
        if busy or (self.thinking is not None and self.thinking.reason and self.state == "wait"):
            block = self._show_thinking()
            if block is not None:
                if busy:
                    block.label = self.state_label
                block.draw(self._spin())
        elif self.thinking is not None:
            self._end_thinking()

    async def _append_text(self, text):
        """Stream reply text into the chat: prose as markdown, fenced code into
        a CodeBlock. Text is split at line starts, where fences can begin."""
        if text.strip():
            self._end_thinking()
        if self.current_source is None:
            self.current_source = {"role": "assistant", "text": ""}
        self.current_source["text"] += text
        self._pending_text += text
        while self._pending_text:
            nl = self._pending_text.find("\n")
            if self.current_code is not None:
                if nl < 0:
                    break  # code goes in whole lines, so a closing fence is seen
                line, self._pending_text = (self._pending_text[:nl + 1],
                                            self._pending_text[nl + 1:])
                s = line.strip()
                if s.startswith(_FENCE) and not s.strip("`~"):
                    self.current_code.finish()
                    self.current_code = None
                    self._line_start = True
                else:
                    self.current_code.add(line)
                continue
            head = self._pending_text.lstrip(" ")
            maybe_fence = bool(head) and any(f.startswith(head[:3]) for f in _FENCE)
            if self._line_start and (maybe_fence or not head):
                if nl < 0:
                    break  # might be a fence: wait for the rest of the line
                line, self._pending_text = (self._pending_text[:nl + 1],
                                            self._pending_text[nl + 1:])
                if line.strip().startswith(_FENCE):
                    self.current_md = None
                    self.current_code = CodeBlock(line.strip()[3:].strip())
                    self.current_code.reply_source = self.current_source
                    await self.chat_log.mount(self.current_code)
                    continue
                await self._append_md(line)
                self._line_start = True
                continue
            if nl < 0:
                chunk, self._pending_text = self._pending_text, ""
            else:
                chunk, self._pending_text = (self._pending_text[:nl + 1],
                                             self._pending_text[nl + 1:])
            await self._append_md(chunk)
            self._line_start = chunk.endswith("\n")
        self._place_caret()

    async def _drop_tail(self, count):
        """Remove the last `count` characters of the reply being written."""
        if self.current_source is not None:
            self.current_source["text"] = self.current_source["text"][:-count]
        held = min(count, len(self._pending_text))
        self._pending_text = self._pending_text[:len(self._pending_text) - held]
        count -= held
        if not count:
            return
        if self.current_code is not None:
            self.current_code.code = self.current_code.code[:-count]
            self.current_code.draw()
        elif self.current_md is not None:
            await self.current_md.update(self.current_md.source[:-count])
        self._place_caret()

    async def _append_md(self, text):
        if self.current_md is None:
            if not text.strip():
                return
            self.current_md = ReplyMarkdown()
            self.current_md.reply_source = self.current_source
            await self.chat_log.mount(self.current_md)
            text = text.lstrip("\n")
        await self.current_md.append(text)

    async def _end_reply_text(self):
        """The model stopped writing (a tool call, a note or the end): show what
        was held back and close an open code block."""
        self._hide_caret()
        pending, self._pending_text = self._pending_text, ""
        if self.current_code is not None:
            if pending.strip() and not pending.strip().startswith(_FENCE):
                self.current_code.add(pending)
            self.current_code.finish()
            self.current_code = None
        elif pending:
            await self._append_md(pending)
        self._line_start = True
        self.current_md = None
        self.current_source = None

    def _record_activity(self, name, args):
        summary = f"{name} {ui._summarize_args(name, args)}"
        if name == "ask_user":
            summary = "asked: " + ui._summarize_args(name, args)
        self.activity.append(("…", "dim", summary))
        path = args.get("path")
        if path and name in ("read", "write", "edit"):
            full = os.path.abspath(os.path.expanduser(str(path)))
            target = self.files_read if name == "read" else self.files_changed
            created = name == "write" and not os.path.exists(full)
            self._pending_file = (target, full, created)
        else:
            self._pending_file = None
        self.refresh_details()

    def _finish_activity(self, icon, style):
        if self.activity:
            _, _, text = self.activity[-1]
            self.activity[-1] = (icon, style, text)
        pending = getattr(self, "_pending_file", None)
        if pending and icon == "✓":
            target, full, created = pending
            if full in target:
                target.remove(full)
            target.append(full)
            if created:
                self.files_created.add(full)
            if self.motion:
                self.file_flash[full] = time.monotonic()
        self._pending_file = None
        self.refresh_details()

    # -- sending a message ----------------------------------------------------------
    def on_text_area_changed(self, event: TextArea.Changed):
        text = event.text_area.text
        hints = self.query_one("#hints", Static)
        if text.startswith("/") and "\n" not in text and " " not in text:
            matches = [(c, d) for c, d in ui.SLASH_COMMANDS.items() if c.startswith(text)]
            if matches:
                t = Text()
                for cmd, desc in matches:
                    t.append(cmd, style="bold cyan")
                    t.append(f"  {desc}\n", style="dim")
                t.rstrip()
                hints.update(t)
                hints.add_class("shown")
                return
        hints.remove_class("shown")

    def has_references(self):
        return bool(self.session.references)

    def _show_references(self):
        from . import references
        refs = self.session.references
        box = self._w("refs")
        if not refs:
            self.ref_glow = None
            _paint(box, Text())
            box.add_class("empty")
            return
        glow = 0.0
        if self.ref_glow is not None:
            glow = 1 - (time.monotonic() - self.ref_glow[1]) / self.REF_GLOW
            if glow <= 0:
                glow, self.ref_glow = 0.0, None
        t = Text()
        for n, ref in enumerate(refs, 1):
            style = "cyan"
            if glow and self.ref_glow and n - 1 == self.ref_glow[0]:
                # just added: it lights up, then settles to the others' colour
                style = f"bold {_hex(_mix((95, 215, 255), (255, 255, 255), _ease(glow)))}"
            t.append(f"⎘ {references.label(ref, n)}", style=style)
            t.append("   ")
        t.append("goes with your next message · Ctrl+V add another · /ref clear", style="dim")
        _paint(box, t)
        box.remove_class("empty")

    @work(thread=True, exclusive=True, group="clipboard")
    def paste_clipboard(self, text_too=True):
        """Ctrl+V or an empty paste: add the clipboard's image as a reference,
        or (with `text_too`) paste its text when there's no image."""
        from . import references
        try:
            ref = self.session.add_reference()
        except references.RefError as e:
            text = references.clipboard_text() if text_too else ""
            if not text and text_too:
                text = self.clipboard  # what was copied inside the app
            if text:
                self.call_from_thread(self.input.insert_pasted, text)
            else:  # nothing to paste: say why (no image, no clipboard tool, ...)
                self.call_from_thread(self.notify, f"Nothing pasted: {e}", severity="warning")
            return
        self.call_from_thread(self._reference_added, ref)

    @work(thread=True, exclusive=True, group="clipboard")
    def add_reference_files(self, paths):
        """Pasted image files (dragged in, or copied in a file manager)."""
        from . import references
        for path in paths:
            try:
                ref = self.session.add_reference(path)
            except references.RefError as e:
                self.call_from_thread(self.notify, f"Couldn't add {os.path.basename(path)}: {e}",
                                      severity="warning")
                continue
            self.call_from_thread(self._reference_added, ref)

    def _reference_added(self, ref):
        """The new reference shows up above the input box (lit up for a moment,
        unless animations are off)."""
        if self.motion:
            self.ref_glow = (len(self.session.references) - 1, time.monotonic())
        self._show_references()

    @work(thread=True, exclusive=True, group="clipboard")
    def action_add_reference(self):
        from . import references
        try:
            ref = self.session.add_reference()
        except references.RefError as e:
            self.call_from_thread(self.notify, f"Couldn't add a reference: {e}",
                                  severity="warning")
            return
        self.call_from_thread(self._reference_added, ref)

    async def on_chat_input_submitted(self, message: ChatInput.Submitted):
        text = message.text.strip() or ("(see the reference)" if self.session.references else "")
        if self.running and text.split()[:1] in (["/forcestop"], ["/unload"]):
            self.input.load_text("")
            self.action_force_stop()
            return
        if self.running:
            self.notify("SuperServe is still answering. Press Esc to stop it first.",
                        severity="warning")
            return
        self.input.load_text("")
        self.input.hist_pos = None
        if not self.history or self.history[-1] != text:
            self.history.append(text)
            try:
                config.append_input_history(text)
            except OSError:
                pass
        if text.startswith("/"):
            await self._slash(text)
            return
        if self.replying_to:
            text = quote(self.replying_to) + "\n\n" + text
            self.set_replying(None)
        await self.send(text)

    async def send(self, text, shown=None):
        """Send a message from the user (typed, or picked from a menu).
        `shown` is the widget the chat shows for it (default: the text)."""
        self.current_md = None
        # Busy from now on, before anything awaits: a second Enter in the
        # meantime must not start a second reply.
        self.running = True
        self.cancel = chat.Cancel()
        try:
            message = self.session.user_message(text)
            self._show_references()
            await self.chat_log.mount(shown or UserMessage(text, message.get("references")))
            self.chat_log.scroll_end(animate=False)
            self.chat_log.anchor()
        except BaseException:
            self.running, self.cancel = False, None
            raise
        self.run_agent(message)

    async def _slash(self, text):
        name = text.split()[0].lower()
        if name in ("/exit", "/quit", "/bye"):
            self.exit()
            return
        if name == "/help":
            await self.chat_log.mount(Note(ui.help_renderable(KEYS_HELP)))
            return
        if name == "/transparent":
            await self.chat_log.mount(Note(self.transparency(text.split()[1:])))
            return
        if name == "/animations":
            await self.chat_log.mount(Note(self.animations(text.split()[1:])))
            return
        notes = []
        if name == "/sessions":
            found = config.list_sessions(limit=15)
            if not found:
                await self.chat_log.mount(Note("  [dim]no saved conversations yet[/]"))
                return
            width = max(self.chat_log.size.width - 4, 40)
            await self.chat_log.mount(Note(ui.sessions_table(
                found, self.session.cwd, width=width,
                on_id=lambda sid: f"app.copy_session_id({sid!r})")))
            await self.chat_log.mount(Note("  [dim]click an id to copy it · continue one "
                                           "with /resume <id>[/]"))
            return
        try:
            chat._handle_slash(text, self.session, say=notes.append)
        except SystemExit:
            self.exit()
            return
        if name == "/clear":
            await self._clear_log()
        elif name == "/resume" and any("resumed" in str(n) for n in notes):
            await self._clear_log()
            self._render_history(self.session.history)
        for n in notes:
            await self.chat_log.mount(Note(n))
        if name in ("/accel", "/resume", "/clear"):
            self._profile_changed()
        if name in ("/ref", "/reference", "/references"):
            self._show_references()
        self.refresh_details()
        self.poll_runtime()

    def _transparent(self, on):
        """Paint no backgrounds. Textual would turn the terminal's default
        colour into a fixed one, so ANSI colours go to the terminal as they
        are while it's on (SuperServe's own colours are exact either way)."""
        self.set_class(on, "-transparent")
        self.ansi_color = True if on else None
        if self.is_running:
            self.refresh_css(animate=False)  # restyle the screens under the app too

    def transparency(self, args):
        """/transparent [on|off]: switch it (saved for next time); no word
        switches it over."""
        on = ui.on_off(args, self.has_class("-transparent"))
        if on is None:
            return "  [dim]/transparent on, /transparent off, or /transparent to switch[/]"
        self._transparent(on)
        try:
            config.set_value("transparent", "true" if on else "false")
        except OSError:
            pass
        return ("  transparent: the terminal's background shows through [dim](/transparent "
                "off to go back)[/]" if on else "  transparent off: SuperServe paints its own "
                "background")

    async def _clear_log(self):
        await self.chat_log.remove_children()
        self._caret = None
        self._show_unseen(False)
        self.current_md = None
        self.current_code, self._pending_text, self._line_start = None, "", True
        self.thinking = None
        self.tool_lines = []
        self.last_stats = {}
        self._tweens.clear()
        self.activity, self.files_read, self.files_changed = [], [], []
        self.files_created, self.file_flash = set(), {}
        self.session_tokens = 0
        self.started = datetime.now()
        await self.chat_log.mount(Note(self._welcome(), "welcome"))

    def _render_history(self, messages):
        """Show a resumed conversation's earlier messages."""
        pending = {}
        for m in messages:
            role = m.get("role")
            if role == "user":
                if str(m.get("content", "")).startswith(chat.AUTO_PREFIX):
                    continue  # SuperServe's own reminder to the model
                content = str(m.get("content", ""))
                about = elaborated(content)
                self.chat_log.mount(ElaborateLine(about, content) if about is not None
                                    else UserMessage(content, m.get("references")))
            elif role == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    try:
                        import json
                        args = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        args = {}
                    line = ToolLine(fn.get("name", "?"), args if isinstance(args, dict) else {})
                    pending[tc.get("id")] = line
                    self.chat_log.mount(line)
                source = {"role": "assistant", "text": str(m.get("content") or "")}
                for part in split_code(source["text"]):
                    if part[0] == "md":
                        md = ReplyMarkdown(part[1])
                        md.reply_source = source
                        self.chat_log.mount(md)
                    else:
                        block = CodeBlock(part[1])
                        block.code = part[2]
                        block.reply_source = source
                        block.finish()
                        self.chat_log.mount(block)
            elif role == "tool":
                line = pending.get(m.get("tool_call_id"))
                if line is not None:
                    content = str(m.get("content", ""))
                    if content == chat.DECLINED_MESSAGE:
                        line.set_result("declined", "yellow")
                    else:
                        line.set_result(*_result_summary(line.tool, chat._succeeded(content),
                                                         content))
        self.chat_log.scroll_end(animate=False)

    @work(thread=True, exclusive=True, group="agent")
    def run_agent(self, message):
        session = self.session
        before = len(session.history)
        session.history.append(message)
        self.cancel = self.cancel or chat.Cancel()
        self.running = True
        out = TuiRenderer(self)
        turn_stats = {}
        loaded_before = (providers.is_cloud(session.model)
                         or chat.model_runtime(session.host, session.model) is not None)
        self.verb = title.pick_verb(self.verb)  # a new word each turn
        self.set_state("wait", "thinking" if loaded_before else chat.SPINNING_UP)
        try:
            reply = chat.agent_turn(session.host, session.model, session.history,
                                    self.confirm, out, cancel=self.cancel, stats=turn_stats,
                                    ask=session.ask, delegate=session.delegate,
                                    nudge_edits=True, **session.turn_limits())
            if reply is None:
                out.line("Hit the limit of tool steps for one message; say \"continue\" "
                         "to keep going.")
            if not loaded_before and turn_stats.get("first_token") is not None:
                prompt_s = (turn_stats.get("prompt_ms") or 0) / 1000
                self.load_seconds = max(turn_stats["first_token"] - prompt_s, 0)
            self.session_tokens += turn_stats.get("completion_tokens") or 0
        except KeyboardInterrupt:
            del session.history[before:]  # forget the interrupted exchange
            out.line("⏹ stopped")
        except Exception as e:  # noqa: BLE001 - a broken reply mustn't close the app
            del session.history[before:]
            text = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
            self.events.append(("note", f"⚠ {text}", "red"))
        finally:
            self.events.append(("end",))
            self.running = False
            self.cancel = None
            self.helpers = {}
            self.set_state("idle")
            session.save()
            self.call_from_thread(self.poll_runtime)
            self.call_from_thread(self.refresh_details)

    # -- actions --------------------------------------------------------------------
    # -- copying, right-click menu and replies ---------------------------------
    def action_copy_session_id(self, sid):
        copy_text(self, sid)
        self.notify(f"Copied {sid} · paste it after /resume", timeout=3)

    def action_copy_or_stop(self):
        """Ctrl+C: copy what's selected; with nothing selected, stop the reply."""
        picked = None
        if isinstance(self.focused, ChatInput) and self.focused.selected_text:
            picked = self.focused.selected_text
        elif self.screen is self.screen_stack[0]:
            picked = self.screen.get_selected_text()
        if picked:
            copy_text(self, picked)
            self.screen.clear_selection()
            self.notify("Copied", timeout=2)
            return
        self.action_stop()

    def _menu_target(self, widget):
        """The chat item a right-click landed on (a reply part, a message, a
        note ...), or None."""
        while widget is not None and widget is not self.chat_log:
            if getattr(widget, "parent", None) is self.chat_log:
                return widget
            widget = widget.parent
        return None

    def _from_the_model(self, widget):
        """True if a widget is (part of) one of the model's replies."""
        item = self._menu_target(widget)
        return isinstance(item, CodeBlock) or getattr(item, "reply_source", None) is not None

    def on_mouse_down(self, event):
        """Right-click on selected text: a menu to reply to it, copy it or ask
        the model to elaborate on it."""
        if event.button != 3 or self.screen is not self.screen_stack[0]:
            return
        if not self.chat_log.region.contains(event.screen_x, event.screen_y):
            return
        event.stop()
        selected = (self.screen.get_selected_text() or "").strip()
        if not selected:
            self.notify("Select some text first (drag over it), then right-click it",
                        timeout=3)
            return
        if any(self._from_the_model(w) for w in self.screen.selections):
            items = [("reply", "Reply"), ("copy", "Copy"), ("elaborate", "Elaborate")]
        else:
            items = [("copy", "Copy")]

        def chosen(choice):
            if choice:
                self.screen.clear_selection()
            if choice == "copy":
                copy_text(self, selected)
                self.notify("Copied", timeout=2)
            elif choice == "reply":
                self.set_replying(selected)
                self.input.focus()
            elif choice == "elaborate":
                self.call_later(self.elaborate, selected)
        self.push_screen(ContextMenu(items, event.screen_x, event.screen_y), chosen)

    def set_replying(self, text):
        """Quote `text` in the next message (None: don't)."""
        self.replying_to = text
        box = self._w("replying")
        if not text:
            box.update("")
            box.add_class("empty")
            return
        import re
        first = re.sub(r"[*_`#>]+|^\s*[-•]\s+", "", text, flags=re.M)
        first = " ".join(first.split())
        first = first[:90] + ("…" if len(first) > 90 else "")
        t = Text("↳ replying to: ", style="cyan")
        t.append(first, style="italic")
        t.append("   (click here to cancel)", style="dim")
        box.update(t)
        box.remove_class("empty")

    async def elaborate(self, text):
        if self.running:
            self.notify("SuperServe is still answering. Ask again when it's done.",
                        severity="warning")
            return
        line = ElaborateLine(text)
        await self.send(line.text, shown=line)

    def on_click(self, event):
        if getattr(event.widget, "id", None) == "replying" and self.replying_to:
            self.set_replying(None)
        if getattr(event.widget, "id", None) == "force" and self.running:
            self.action_force_stop()

    def action_stop(self):
        if not self.running or isinstance(self.screen,
                                          (ConfirmScreen, QuestionScreen, ContextMenu)):
            raise SkipAction()  # let the input / approval dialog handle the key
        if self.cancel is not None:
            if self.cancel.is_set():  # Esc again: it isn't stopping fast enough
                self.action_force_stop()
                return
            self.cancel.trigger()
            self.set_state("wait", "stopping")

    def action_force_stop(self):
        """Stop the reply and every local model right away, freeing their
        memory: for a model that is swamping the computer."""
        if self.cancel is not None:
            self.cancel.trigger()
        if self.running:
            self.set_state("wait", "force-stopping")
        self.border.flash()
        self._force_stop()

    @work(thread=True, group="force")
    def _force_stop(self):
        from . import memory
        line = memory.describe(memory.force_stop(self.session.host))
        self.events.append(("note", "■ " + line, None))
        self.call_from_thread(self.poll_runtime)

    def action_quit_if_empty(self):
        if self.input.text:
            raise SkipAction()
        self.exit()

    def action_cycle_profile(self):
        if self.running:
            self.notify("Change the speed profile after this reply (Esc stops it).",
                        severity="warning")
            return
        order = list(accel.PROFILE_NAMES)
        nxt = order[(order.index(self.session.profile) + 1) % len(order)]
        self.session.set_profile(nxt)
        prof = accel.profile(nxt)
        self.notify(f"{nxt}: {prof['description']}" +
                    (f" (helpers on {accel.helper_model()})" if accel.is_active(nxt) else ""),
                    title="Speed profile")
        self._profile_changed()

    def action_toggle_panel(self):
        self.query_one("#side").toggle_class("hidden")

    def action_toggle_auto(self):
        self.confirm.state["allow_all"] = not self.confirm.state["allow_all"]
        if self.confirm.state["allow_all"]:
            self.notify("Auto-approve on: commands and file changes run without asking.",
                        severity="warning")
        else:
            self.notify("Auto-approve off: SuperServe asks before commands and file changes.")
        self.refresh_details()

    async def action_new_chat(self):
        if self.running:
            self.notify("Stop the current reply first (Esc).", severity="warning")
            return
        await self._slash("/clear")

    async def action_quit(self):
        self.exit()

    def exit(self, *args, **kwargs):
        # Release an agent thread that is waiting for a reply, an approval or
        # answers, however the app is closing.
        self.closing = True
        if self.cancel is not None:
            self.cancel.trigger()
        super().exit(*args, **kwargs)

    def on_unmount(self):
        self.closing = True
        if self.cancel is not None:
            self.cancel.trigger()


def _until(iso):
    """'2026-12-11T23:52:44.88-06:00' -> 'in 4m'."""
    try:
        ts = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        sec = (ts - datetime.now(ts.tzinfo)).total_seconds()
    except Exception:
        return "?"
    if sec <= 0:
        return "soon"
    if sec > 10 * 365 * 86400:
        return "never (kept loaded)"
    return f"in {ui.fmt_seconds(sec)}"


def run(model, host=chat.DEFAULT_HOST, auto_approve=False, resume=None):
    """Run the full-screen chat; returns the session id it was saved under."""
    app = SuperServeApp(model, host, auto_approve=auto_approve, resume=resume)
    app.run()
    app.session.save()
    return app.session.id
