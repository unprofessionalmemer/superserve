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
import os
import threading
import time
from datetime import datetime

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import events, work
from textual.actions import SkipAction
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Markdown, Static, TextArea

from . import chat, config, tools, ui

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

KEYS_HELP = (
    ("Enter", "send"),
    ("Alt+Enter / Ctrl+J", "new line"),
    ("↑ / ↓", "earlier messages (at the top / bottom line)"),
    ("Esc or Ctrl+C", "stop the current reply"),
    ("Ctrl+B", "show / hide the side panel"),
    ("Ctrl+T", "toggle auto-approve"),
    ("Ctrl+L", "new conversation"),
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

    def wait(self, label="thinking"):
        self.app.set_state("wait", label)

    def progress(self, tokens, seconds):
        self.app.live_tokens = tokens
        self.app.live_seconds = seconds
        if self.app.state != "stream":
            self.app.set_state("stream")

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


class TuiConfirm:
    """confirm(name, args) for agent_turn: asks in a dialog and waits."""

    def __init__(self, app, auto_approve=False):
        self.app = app
        self.state = {"allow_all": auto_approve}

    def __call__(self, name, args):
        if name not in tools.MUTATING_TOOLS or self.state["allow_all"]:
            return True
        holder = {"answer": None, "done": threading.Event()}
        self.app.events.append(("confirm", name, args, holder))
        while not holder["done"].wait(0.1):
            if self.app.cancel is not None and self.app.cancel.is_set():
                return False
        answer = holder["answer"]
        if answer == "always":
            self.state["allow_all"] = True
            self.app.call_from_thread(self.app.refresh_details)
            return True
        return answer == "yes"


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

class UserMessage(Static):
    def __init__(self, text):
        t = Text("› ", style="bold cyan")
        t.append(text)
        super().__init__(t, classes="user")


class Note(Static):
    """A line from SuperServe itself (command output, errors, notices)."""

    def __init__(self, renderable, kind="info"):
        if isinstance(renderable, str):
            renderable = Text.from_markup(renderable)
        super().__init__(renderable, classes=f"note {kind}")


class ToolLine(Static):
    """⏺ bash  ls -la   then   ⎿ result summary"""

    def __init__(self, name, args):
        self.tool = name
        self.head = Text("⏺ ", style="cyan")
        self.head.append(name, style="bold cyan")
        self.head.append("  " + ui._summarize_args(name, args))
        super().__init__(self.head, classes="tool")

    def set_result(self, summary, style="dim"):
        t = self.head.copy()
        t.append("\n  ⎿ " + summary, style=style)
        self.update(t)


def _result_summary(name, ok, output):
    output = (output or "").rstrip()
    lines = output.splitlines()
    if name == "read" and ok and lines:
        return f"read {max(len(lines) - 1, 0)} lines", "dim"
    if not lines:
        return "(no output)", "dim"
    summary = lines[0][:200]
    if len(lines) > 1:
        summary += f"  … +{len(lines) - 1} lines"
    bad = not ok or summary.startswith("Error")
    return summary, "red" if bad else "dim"


class ChatInput(TextArea):
    """Multi-line input: Enter sends, Alt+Enter / Ctrl+J / Shift+Enter add a
    line, ↑ / ↓ on the first / last line go through earlier messages."""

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
            if text.strip():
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


class ConfirmScreen(ModalScreen):
    """Asks before a command runs or a file changes."""

    BINDINGS = [
        Binding("y", "answer('yes')", "Allow"),
        Binding("n", "answer('no')", "Deny"),
        Binding("a", "answer('always')", "Always"),
        Binding("escape", "answer('no')", "Deny", show=False),
    ]

    def __init__(self, name, args):
        super().__init__()
        self.title_text, self.body = ui.tool_request_parts(name, args)

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(Text(f"SuperServe wants to {self.title_text}", style="bold yellow"),
                         id="dialog-title")
            with VerticalScroll(id="dialog-body"):
                yield Static(self.body)
            with Horizontal(id="dialog-buttons"):
                # Text labels: a plain "[y]" would be read as a style tag.
                yield Button(Text("Allow (y)"), id="yes", variant="success")
                yield Button(Text("Deny (n)"), id="no", variant="error")
                yield Button(Text("Always this chat (a)"), id="always", variant="primary")

    def on_mount(self):
        self.query_one("#no", Button).focus()

    def on_button_pressed(self, event: Button.Pressed):
        self.dismiss(event.button.id)

    def action_answer(self, answer):
        self.dismiss(answer)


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
    .tool { margin: 0 0 0 1; }
    .note { margin: 0 0 0 1; color: $text-muted; }
    .note.error { color: $error; }
    .note.welcome { margin: 0; color: $text; }
    Markdown { margin: 0 0 0 1; padding: 0; background: transparent; }
    .panel { margin: 1 0 0 0; }
    #composer { height: auto; max-height: 10; border-top: tall $primary-background; }
    #hints { height: auto; color: $text-muted; padding: 0 1; display: none; }
    #hints.shown { display: block; }
    ChatInput { height: auto; max-height: 8; padding: 0 1; background: transparent; }
    #statusbar { height: 1; background: $boost; }
    #status-left { width: 1fr; padding: 0 1; }
    #status-right { width: auto; padding: 0 1; }
    ConfirmScreen { align: center middle; }
    #dialog { width: 90%; max-width: 110; height: auto; max-height: 85%;
              border: thick $warning; background: $surface; padding: 0 1; }
    #dialog-title { margin: 0 0 1 0; }
    #dialog-body { height: auto; max-height: 30; }
    #dialog-buttons { height: auto; margin: 1 0 0 0; align: center middle; }
    #dialog-buttons Button { margin: 0 1; }
    """

    BINDINGS = [
        Binding("escape", "stop", "Stop", priority=True, show=False),
        Binding("ctrl+c", "stop", "Stop", priority=True, show=False),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("ctrl+d", "quit_if_empty", "Quit", show=False),
        Binding("ctrl+b", "toggle_panel", "Panel"),
        Binding("ctrl+t", "toggle_auto", "Auto-approve"),
        Binding("ctrl+l", "new_chat", "New chat"),
    ]

    def __init__(self, model, host=chat.DEFAULT_HOST, auto_approve=False, resume=None,
                 system=None):
        super().__init__()
        self.confirm = TuiConfirm(self, auto_approve)
        self.session = chat.ChatSession(model, host, system=system, confirm=self.confirm)
        self.resume = resume
        if resume:
            self.session.load(resume)
        self.events = collections.deque()
        self.cancel = None
        self.running = False
        self.state, self.state_label, self.state_since = "idle", "", time.monotonic()
        self.live_tokens, self.live_seconds = 0, 0.0
        self.current_md = None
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
            yield Static(id="hints")
            yield ChatInput(self.history, id="input")
        with Horizontal(id="statusbar"):
            yield Static(id="status-left")
            yield Static(id="status-right")

    def on_mount(self):
        self.chat_log = self.query_one("#chat", VerticalScroll)
        self.chat_log.anchor()
        self.input = self.query_one("#input", ChatInput)
        self.input.focus()
        if self.size.width < 100:
            self.query_one("#side").add_class("hidden")
        self.chat_log.mount(Note(self._welcome(), "welcome"))
        if self.resume:
            self._render_history(self.session.history)
        self.set_interval(0.05, self._drain)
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

    def _tick(self):
        left = Text()
        elapsed = time.monotonic() - self.state_since
        spin = SPINNER[int(time.monotonic() * 10) % len(SPINNER)]
        if self.state == "wait":
            left.append(f"{spin} {self.state_label} {ui.fmt_seconds(elapsed)}", style="yellow")
        elif self.state == "stream":
            tps = self.live_tokens / self.live_seconds if self.live_seconds > 0.3 else 0
            left.append(f"{spin} writing", style="green")
            left.append(f" · {tps:.1f} tok/s · {self.live_tokens} tokens", style="dim")
        elif self.state == "confirm":
            left.append("waiting for your answer", style="yellow")
        else:
            left.append("ready", style="green")
            if self.last_stats.get("seconds"):
                s = self.last_stats
                left.append(f" · last reply {ui.fmt_seconds(s['seconds'])}", style="dim")
                if s.get("tokens_per_second"):
                    left.append(f" · {s['tokens_per_second']:.1f} tok/s", style="dim")
        self.query_one("#status-left", Static).update(left)

        right = Text()
        used = self.last_stats.get("context_tokens")
        window = (self.runtime or {}).get("context_length")
        if used and window:
            right.append("context ", style="dim")
            right.append_text(ui.context_bar(used, window, width=8))
            right.append("  ")
        if self.confirm.state["allow_all"]:
            right.append("auto-approve ", style="yellow")
        hint = "Esc stop" if self.running else "^B panel  ^Q quit"
        right.append(hint, style="dim")
        self.query_one("#status-right", Static).update(right)

    # -- details: top bar and side panel ---------------------------------------
    def refresh_details(self):
        top = Text()
        top.append("✦ SuperServe", style="bold cyan")
        top.append("   ")
        top.append(self.session.model, style="bold")
        top.append("   " + ui.short_path(self.session.cwd), style="dim")
        self.query_one("#topbar", Static).update(top)

        self.query_one("#p-model", Static).update(self._panel_model())
        self.query_one("#p-speed", Static).update(self._panel_speed())
        self.query_one("#p-context", Static).update(self._panel_context())
        self.query_one("#p-session", Static).update(self._panel_session())
        self.query_one("#p-activity", Static).update(self._panel_activity())
        self.query_one("#p-files", Static).update(self._panel_files())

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
            gpu = r["gpu_share"]
            bar = Text("█" * round(gpu * 12), style="green")
            bar.append("█" * (12 - round(gpu * 12)), style="blue")
            rows.append(("runs on", bar))
            rows.append(("", Text.assemble((f"GPU {gpu:.0%}", "green"), " · ",
                                           (f"CPU {1 - gpu:.0%}", "blue"))))
            rows.append(("memory", f"{ui.fmt_bytes(r['size'])}"
                                   f"  ({ui.fmt_bytes(r['vram'])} on GPU)"))
            if r.get("context_length"):
                rows.append(("window", f"{r['context_length']:,} tokens"))
            if r.get("expires_at"):
                rows.append(("unloads", _until(r["expires_at"])))
        else:
            rows.append(("status", Text("not loaded (loads on first message)", style="dim")))
        return self._section("Model", rows)

    def _panel_speed(self):
        s = self.last_stats
        if not s.get("seconds"):
            return self._section("Speed", [("", Text("after the first reply", style="dim"))])
        rows = [("reply", ui.fmt_seconds(s["seconds"]))]
        if s.get("first_token") is not None:
            rows.append(("1st token", ui.fmt_seconds(s["first_token"])))
        if s.get("tokens_per_second"):
            rows.append(("writing", f"{s['tokens_per_second']:.1f} tok/s"))
        if s.get("prompt_per_second"):
            rows.append(("reading", f"{s['prompt_per_second']:.0f} tok/s"))
        if s.get("completion_tokens"):
            rows.append(("tokens out", f"{s['completion_tokens']:,}"))
        if self.load_seconds:
            rows.append(("model load", ui.fmt_seconds(self.load_seconds)))
        if self.session_tokens:
            rows.append(("this chat", f"{self.session_tokens:,} tokens written"))
        return self._section("Speed", rows)

    def _panel_context(self):
        used = self.last_stats.get("context_tokens")
        window = (self.runtime or {}).get("context_length")
        if not used or not window:
            return self._section("Context", [("", Text("after the first reply", style="dim"))])
        rows = [("used", Text.assemble(ui.context_bar(used, window, width=12))),
                ("", f"{used:,} of {window:,} tokens")]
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
            rows.append((Text("changed", style="yellow"), self._show_path(path)))
        for path in self.files_read[-8:]:
            rows.append(("read", self._show_path(path)))
        return self._section("Files", rows)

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
    async def _drain(self):
        if self._draining or not self.events:
            return
        self._draining = True
        try:
            while self.events:
                event = self.events.popleft()
                kind = event[0]
                if kind == "text":
                    parts = [event[1]]
                    while self.events and self.events[0][0] == "text":
                        parts.append(self.events.popleft()[1])
                    await self._append_text("".join(parts))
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
                        self.tool_lines[-1].set_result(summary, style)
                    self._finish_activity("✓" if style == "dim" else "✗",
                                          "green" if style == "dim" else "red")
                elif kind == "declined":
                    if self.tool_lines:
                        self.tool_lines[-1].set_result("declined", "yellow")
                    self._finish_activity("⊘", "yellow")
                elif kind == "confirm":
                    _, name, args, holder = event
                    self.set_state("confirm")

                    def answered(answer, holder=holder):
                        holder["answer"] = answer
                        holder["done"].set()
                        self.set_state("wait", f"running {name}")
                    self.push_screen(ConfirmScreen(name, args), answered)
                elif kind == "stats":
                    self.last_stats = event[1]
                    self.refresh_details()
                elif kind == "note":
                    self.current_md = None
                    await self.chat_log.mount(Note(event[1], "info"))
        finally:
            self._draining = False

    async def _append_text(self, text):
        if self.current_md is None:
            if not text.strip():
                return
            self.current_md = Markdown()
            await self.chat_log.mount(self.current_md)
            text = text.lstrip("\n")
        await self.current_md.append(text)

    def _record_activity(self, name, args):
        summary = f"{name} {ui._summarize_args(name, args)}"
        self.activity.append(("…", "dim", summary))
        path = args.get("path")
        if path and name in ("read", "write", "edit"):
            full = os.path.abspath(os.path.expanduser(str(path)))
            target = self.files_read if name == "read" else self.files_changed
            self._pending_file = (target, full)
        else:
            self._pending_file = None
        self.refresh_details()

    def _finish_activity(self, icon, style):
        if self.activity:
            _, _, text = self.activity[-1]
            self.activity[-1] = (icon, style, text)
        pending = getattr(self, "_pending_file", None)
        if pending and icon == "✓":
            target, full = pending
            if full in target:
                target.remove(full)
            target.append(full)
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

    async def on_chat_input_submitted(self, message: ChatInput.Submitted):
        text = message.text.strip()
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
        self.current_md = None
        await self.chat_log.mount(UserMessage(text))
        self.chat_log.scroll_end(animate=False)
        self.chat_log.anchor()
        self.run_agent(text)

    async def _slash(self, text):
        name = text.split()[0].lower()
        if name in ("/exit", "/quit", "/bye"):
            self.exit()
            return
        if name == "/help":
            await self.chat_log.mount(Note(ui.help_renderable(KEYS_HELP)))
            return
        notes = []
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
        self.refresh_details()
        self.poll_runtime()

    async def _clear_log(self):
        await self.chat_log.remove_children()
        self.current_md = None
        self.tool_lines = []
        self.last_stats = {}
        self.activity, self.files_read, self.files_changed = [], [], []
        self.session_tokens = 0
        self.started = datetime.now()
        await self.chat_log.mount(Note(self._welcome(), "welcome"))

    def _render_history(self, messages):
        """Show a resumed conversation's earlier messages."""
        pending = {}
        for m in messages:
            role = m.get("role")
            if role == "user":
                self.chat_log.mount(UserMessage(str(m.get("content", ""))))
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
                if m.get("content"):
                    self.chat_log.mount(Markdown(str(m["content"])))
            elif role == "tool":
                line = pending.get(m.get("tool_call_id"))
                if line is not None:
                    content = str(m.get("content", ""))
                    if content == chat.DECLINED_MESSAGE:
                        line.set_result("declined", "yellow")
                    else:
                        line.set_result(*_result_summary(line.tool, True, content))
        self.chat_log.scroll_end(animate=False)

    @work(thread=True, exclusive=True, group="agent")
    def run_agent(self, text):
        session = self.session
        before = len(session.history)
        session.history.append({"role": "user", "content": text})
        self.cancel = chat.Cancel()
        self.running = True
        out = TuiRenderer(self)
        turn_stats = {}
        loaded_before = chat.model_runtime(session.host, session.model) is not None
        self.set_state("wait", "thinking" if loaded_before else "loading the model")
        try:
            reply = chat.agent_turn(session.host, session.model, session.history,
                                    self.confirm, out, cancel=self.cancel, stats=turn_stats)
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
        except RuntimeError as e:
            del session.history[before:]
            self.events.append(("note", f"⚠ {e}", None))
        finally:
            self.running = False
            self.cancel = None
            self.set_state("idle")
            session.save()
            self.call_from_thread(self.poll_runtime)
            self.call_from_thread(self.refresh_details)

    # -- actions --------------------------------------------------------------------
    def action_stop(self):
        if not self.running or isinstance(self.screen, ConfirmScreen):
            raise SkipAction()  # let the input / approval dialog handle the key
        if self.cancel is not None:
            self.cancel.trigger()
            self.set_state("wait", "stopping")

    def action_quit_if_empty(self):
        if self.input.text:
            raise SkipAction()
        self.exit()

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
        if self.cancel is not None:
            self.cancel.trigger()
        self.exit()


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
