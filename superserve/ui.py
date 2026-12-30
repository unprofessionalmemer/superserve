"""Terminal UI for SuperServe: rendered markdown, prompts, panels and tables.

Built on rich (output) and prompt_toolkit (input). The chat agent talks to a
renderer through a small interface (text / line / wait / tool_call /
tool_result / declined / end); RichRenderer here is the terminal version and
chat._Renderer the plain one used when output is piped.
"""

import contextlib
import difflib
import os
import re
import signal
import threading
import time
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

console = Console(highlight=False)

ACCENT = "cyan"


def short_path(path):
    """Show a path with the home directory as ~."""
    path = str(path)
    home = str(Path.home())
    if path == home or path.startswith(home + os.sep):
        return "~" + path[len(home):]
    return path


# ---------------------------------------------------------------------------
# Ctrl+C that never lands mid-print
# ---------------------------------------------------------------------------

_drawing = {"depth": 0, "deferred": False}


def _on_sigint(signum, frame):
    if _drawing["depth"]:
        _drawing["deferred"] = True  # raise once the screen update is done
        return
    raise KeyboardInterrupt


@contextlib.contextmanager
def _drawing_guard():
    """Hold off Ctrl+C while the screen is being updated, so stopping a reply
    never leaves a half-drawn line behind. The interrupt fires right after."""
    _drawing["depth"] += 1
    try:
        yield
    finally:
        _drawing["depth"] -= 1
        if not _drawing["depth"] and _drawing["deferred"]:
            _drawing["deferred"] = False
            raise KeyboardInterrupt


_saved_tty = {"attrs": None}


@contextlib.contextmanager
def _no_echo():
    """Stop the terminal echoing keys (including ^C) while the agent answers.

    The live region pads lines to the full width, so an echoed "^C" wraps onto
    a new line the renderer doesn't know about and the region can't be erased
    cleanly. Keys typed meanwhile are kept for the next prompt."""
    import sys
    try:
        import termios
        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            raise OSError
        saved = termios.tcgetattr(fd)
    except (ImportError, OSError, ValueError, AttributeError):
        yield
        return
    quiet = list(saved)
    quiet[3] &= ~(termios.ECHO | getattr(termios, "ECHOCTL", 0))
    termios.tcsetattr(fd, termios.TCSANOW, quiet)
    _saved_tty["attrs"] = (fd, saved, quiet)
    try:
        yield
    finally:
        _saved_tty["attrs"] = None
        termios.tcsetattr(fd, termios.TCSANOW, saved)


@contextlib.contextmanager
def _echo_restored():
    """Turn echo back on briefly (to ask the user something)."""
    state = _saved_tty["attrs"]
    if state is None:
        yield
        return
    import termios
    fd, saved, quiet = state
    termios.tcsetattr(fd, termios.TCSANOW, saved)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, quiet)


@contextlib.contextmanager
def safe_interrupts():
    """While the agent answers: defer Ctrl+C until any screen update is done,
    and don't echo keys (main thread only)."""
    try:
        previous = signal.signal(signal.SIGINT, _on_sigint)
    except ValueError:  # not the main thread
        yield
        return
    try:
        with _no_echo():
            yield
    finally:
        signal.signal(signal.SIGINT, previous)
        _drawing.update(depth=0, deferred=False)


# ---------------------------------------------------------------------------
# Streaming markdown renderer
# ---------------------------------------------------------------------------

def split_markdown(text):
    """Split streamed markdown into (finished, pending).

    `finished` ends at the last blank line that is outside a code fence, so it
    can be rendered for good; `pending` is still being written."""
    in_fence = False
    cut = 0
    pos = 0
    for line in text.splitlines(keepends=True):
        pos += len(line)
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
        elif not stripped and not in_fence and line.endswith("\n"):
            cut = pos
    return text[:cut], text[cut:]


class _Trimmed:
    """Render something without blank lines at its top or bottom, so the
    spacing between streamed blocks is always exactly one blank line (rich
    starts some blocks, like loose list items, with a blank line of its own)."""

    def __init__(self, renderable):
        self.renderable = renderable

    def __rich_console__(self, con, options):
        from rich.segment import Segment
        lines = con.render_lines(self.renderable, options, pad=False)
        blank = lambda line: not "".join(seg.text for seg in line).strip()
        while lines and blank(lines[0]):
            lines.pop(0)
        while lines and blank(lines[-1]):
            lines.pop()
        for line in lines:
            yield from line
            yield Segment.line()


def _markdown(text):
    return _Trimmed(Padding(Markdown(text, code_theme="monokai"), (0, 0, 0, 2)))


IMAGE_ENDINGS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")


def image_read_summary(output):
    """'image read by mimo-v2.6' for the read tool on an image, else None."""
    first = (output or "").split("\n", 1)[0]
    if " is an image (" in first and " read it:" in first:
        return "image (" + first.split(" is an image (", 1)[1].split(")", 1)[0] + \
            ") read by " + first.rsplit(" read it:", 1)[0].rsplit(" ", 1)[-1]
    return None


def _summarize_args(name, args):
    """One-line summary of a tool call's arguments for the activity line."""
    if name == "bash":
        return " ".join(str(args.get("command", "")).split())
    if name in ("read", "ls"):
        path = short_path(args.get("path", "."))
        image = str(args.get("path", "")).lower().endswith(IMAGE_ENDINGS)
        return f"{path}  (image)" if name == "read" and image else path
    if name == "write":
        n = str(args.get("content", "")).count("\n") + 1
        return f"{short_path(args.get('path', ''))}  ({n} line{'' if n == 1 else 's'})"
    if name == "edit":
        return short_path(args.get("path", ""))
    if name == "accelgen":
        return accel_summary(args)
    if name == "web_search":
        return " ".join(str(args.get("query", "")).split())

    if name in ("web_fetch", "open_url"):
        offset = args.get("offset")
        return str(args.get("url", "")) + (f"  (from {offset})" if offset else "")
    if name == "ask_user":
        qs = args.get("questions")
        if isinstance(qs, list) and len(qs) > 1:
            return f"{len(qs)} questions"
        q = qs[0] if isinstance(qs, list) and qs else (qs if isinstance(qs, dict) else args)
        text = q.get("question", "") if isinstance(q, dict) else str(q)
        return " ".join(str(text).split())
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def web_result_summary(name, output):
    """'6 results' / 'Array.prototype.map() - MDN · 5,900 characters'."""
    lines = (output or "").strip().splitlines()
    if not lines or lines[0].startswith("Error"):
        return lines[0] if lines else "(no output)"
    if name == "web_search":
        n = sum(1 for ln in lines if re.match(r"\d+\. ", ln))
        return f"{n} result{'s' * (n != 1)}" if n else lines[0]
    title = lines[0] if not lines[0].startswith("http") else ""
    size = len(output)
    more = "  (more to read)" if "more characters" in output else ""
    return f"{title or 'read the page'} · {size:,} characters{more}"


def accel_summary(args):
    """'3 tasks in parallel' / 'workflow feature: add pagination' for an accelgen call."""
    def count(v):
        return len(v) if isinstance(v, list) else 1
    if args.get("workflow"):
        wf = args["workflow"] if isinstance(args["workflow"], dict) else {"name": args["workflow"]}
        inp = " ".join(str(wf.get("input", "")).split())
        return f"workflow {wf.get('name', '?')}" + (f": {inp}" if inp else "")
    if args.get("tasks"):
        return f"{count(args['tasks'])} tasks in parallel"
    if args.get("chain"):
        return f"chain of {count(args['chain'])} tasks"
    if args.get("goal"):
        return "goal: " + " ".join(str(args["goal"]).split())
    if args.get("task"):
        agent = args.get("agent")
        return (f"{agent}: " if agent else "") + " ".join(str(args["task"]).split())
    return ""


def accel_result_summary(output):
    """First line of an accelgen result: 'Helpers finished 3 of 3 task(s) in 41s (…)'."""
    first = (output or "").strip().splitlines()
    return first[0] if first else "(no output)"


def answers_summary(output):
    """'Scope: Just this file · Style: "tabs" (their own words)' from an ask_user result."""
    lines = (output or "").splitlines()
    picked = [l[2:] for l in lines if l.startswith("- ")]
    return " · ".join(picked) if picked else (lines[0] if lines else "")


SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
STILL = "⋯"  # in place of a spinner while animations are off


def animations_on():
    from . import config
    try:
        return bool(config.get("animations"))
    except Exception:
        return True


def on_off(args, current):
    """True or False for "on" / "off" (and the like), the opposite of
    `current` when no word is given, or None for anything else."""
    word = args[0].lower() if args else ""
    if word in ("on", "true", "yes"):
        return True
    if word in ("off", "false", "no"):
        return False
    return (not current) if not word else None


class RichRenderer:
    """Renders the agent's streamed reply as markdown while it arrives.

    Finished blocks (up to a blank line outside a code block) are printed for
    good; the block still being written is shown in a live region below them,
    along with a "⋯ thinking 5s" status while nothing is arriving."""

    DELAY = 1.0  # seconds of silence before the status appears

    def __init__(self, con=None):
        self.console = con or console
        self.pending = ""
        self.wrote_text = False
        self._printed_block = False  # a markdown block is on screen above
        self._label = None
        self._since = 0.0
        self._live = None
        self._lock = threading.RLock()
        self.reason = ""          # a thinking model's reasoning, while it thinks
        self._reason_since = None
        self.spinner = animations_on()

    # -- live region ---------------------------------------------------------
    def _render(self):
        parts = []
        if self.pending.strip():
            if self._printed_block:
                parts.append(Text(""))  # same gap as between printed blocks
            max_lines = max(self.console.height - 4, 5)
            lines = self.pending.splitlines()
            if len(lines) > max_lines:
                # Too tall to redraw in place: show the most recent lines plainly.
                parts.append(Padding(Text("\n".join(lines[-max_lines:])), (0, 0, 0, 2)))
            else:
                parts.append(_markdown(self.pending))
        if self.reason.strip():
            elapsed = time.monotonic() - self._reason_since
            lines = self.reason.strip().splitlines()
            t = Text(f"  ∴ thinking {int(elapsed)}s", style="dim")
            if len(lines) > 6:
                t.append("\n    …", style="dim italic")
            for line in lines[-6:]:
                t.append("\n    " + line, style="dim italic")
            parts.append(t)
        elif self._label is not None:
            elapsed = time.monotonic() - self._since
            if elapsed >= self.DELAY:
                mark = (SPINNER[int(time.monotonic() * 10) % len(SPINNER)] if self.spinner
                        else STILL)
                parts.append(Text(f"  {mark} {self._label} {int(elapsed)}s", style="dim"))
        return Group(*parts)

    def _end_reasoning(self):
        """Replace the streamed reasoning with one line saying how long it took."""
        if self.reason.strip():
            seconds = time.monotonic() - self._reason_since
            self.reason, self._reason_since = "", None
            self._stop_live()
            self.console.print(Text(f"  ∴ thought for {fmt_seconds(seconds)}", style="dim"))
            self._printed_block = False
        self.reason = ""

    def _ensure_live(self):
        if self._live is None:
            self._live = Live(get_renderable=self._render, console=self.console,
                              refresh_per_second=8, transient=True,
                              redirect_stdout=False, redirect_stderr=False)
            self._live.start()

    def _stop_live(self):
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _print_block(self, text):
        if not text.strip():
            return
        if self._printed_block:
            self.console.print()  # blank line between paragraphs
        self.console.print(_markdown(text))
        self._printed_block = True

    def _commit(self):
        """Print finished markdown above the live region."""
        done, self.pending = split_markdown(self.pending)
        self._print_block(done)

    # -- renderer interface --------------------------------------------------
    def wait(self, label="thinking"):
        with _drawing_guard(), self._lock:
            if self._label != label:
                self._since = time.monotonic()
            self._label = label
            self._ensure_live()

    def reasoning(self, frag):
        if not frag:
            return
        with _drawing_guard(), self._lock:
            if self._reason_since is None:
                self._reason_since = time.monotonic()
            self.reason += frag
            self._ensure_live()

    def text(self, frag):
        if not frag:
            return
        with _drawing_guard(), self._lock:
            if frag.strip():
                self._end_reasoning()
            self._label = None
            self.pending += frag
            self.wrote_text = True
            self._ensure_live()
            self._commit()

    def drop_tail(self, count):
        """Take back the last `count` characters of the reply (a loop), as far
        as they aren't printed for good yet."""
        with _drawing_guard(), self._lock:
            self.pending = self.pending[:max(0, len(self.pending) - count)]

    def flush(self):
        """Print everything pending and close the live region (e.g. before
        asking the user something)."""
        with _drawing_guard(), self._lock:
            self._end_reasoning()
            self._label = None
            done, self.pending = self.pending, ""
            # Clear the live region first, then print: printing into a live
            # region that is about to be erased can leave a stray line behind.
            self._stop_live()
            self._print_block(done)

    def line(self, text, style=None):
        with _drawing_guard():
            self.flush()
            self.console.print(text, style=style)
            self._printed_block = False

    def tool_call(self, name, args):
        with _drawing_guard():
            self.flush()
            self._printed_block = False
            t = Text("  ⏺ ", style=ACCENT)
            t.append(name, style=f"bold {ACCENT}")
            t.append("  " + _summarize_args(name, args), style="default")
            self.console.print(t, overflow="ellipsis", no_wrap=True)

    def tool_result(self, name, ok, output):
        output = (output or "").rstrip()
        lines = output.splitlines()
        if name == "ask_user" and ok:
            self.console.print(Text("    ⎿ " + answers_summary(output), style="cyan"),
                               overflow="ellipsis", no_wrap=True)
            return
        if name == "accelgen":
            self.console.print(Text("    ⎿ " + accel_result_summary(output),
                                    style="green" if ok else "red"),
                               overflow="ellipsis", no_wrap=True)
            return
        if name == "read" and ok and image_read_summary(output):
            summary = image_read_summary(output)
        elif name == "read" and ok and lines:
            summary = f"read {max(len(lines) - 1, 0)} lines"
        elif name in ("web_search", "web_fetch") and ok and lines:
            summary = web_result_summary(name, output)
        elif not lines:
            summary = "(no output)"
        else:
            summary = lines[0]
            if len(lines) > 1:
                summary += f"  … +{len(lines) - 1} lines"
        style = "red" if not ok or summary.startswith("Error") else "dim"
        self.console.print(Text("    ⎿ " + summary, style=style),
                           overflow="ellipsis", no_wrap=True)

    def declined(self):
        self.console.print(Text("    ⎿ declined", style="yellow"))

    def end(self):
        self.flush()

    def subagent(self, kind, data):
        """Progress from accelerated generation's helpers (called from their threads)."""
        line = helper_line(kind, data)
        if line is None:
            return
        with _drawing_guard(), self._lock:
            label = self._label
            self.flush()
            self.console.print(line, overflow="ellipsis", no_wrap=True)
            self._printed_block = False
            if label:  # keep the "⋯ helpers working" status going
                self._label = label
                self._ensure_live()


def helper_line(kind, data):
    """A one-line Text for a helper progress event, or None to show nothing."""
    if kind == "swap":
        return Text(f"    ⇄ {data.get('text', '')}", style="dim")
    if kind == "phase":
        return Text(f"    ▸ {data.get('title', '')}", style=f"bold {ACCENT}")
    if kind == "start":
        t = Text(f"    ◇ {data['index']} ", style="dim")
        t.append(data["agent"], style="bold")
        t.append("  " + " ".join(str(data.get("task", "")).split()), style="dim")
        return t
    if kind == "tool":
        t = Text(f"      {data['index']} ", style="dim")
        t.append(data["name"], style=ACCENT)
        t.append("  " + _summarize_args(data["name"], data.get("args") or {}), style="dim")
        return t
    if kind == "check":
        problems = data.get("problems") or []
        t = Text(f"      {data['index']} ", style="dim")
        t.append("check: ", style="yellow")
        t.append(problems[0] + (f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""),
                 style="dim")
        return t
    if kind == "done":
        if data.get("aborted"):
            icon, style, word = "⊘", "yellow", "stopped"
        elif data.get("ok"):
            icon, style, word = "◆", "green", "done"
        else:
            icon, style, word = "✗", "red", "failed"
        t = Text(f"    {icon} {data['index']} ", style=style)
        t.append(data["agent"], style=f"bold {style}")
        extra = f"  {word} in {fmt_seconds(data.get('seconds') or 0)}"
        if data.get("tokens"):
            extra += f" · {data['tokens']} tokens"
        t.append(extra, style="dim")
        return t
    return None


# ---------------------------------------------------------------------------
# Asking before a tool runs
# ---------------------------------------------------------------------------

def _lexer_for(path):
    try:
        return Syntax.guess_lexer(str(path), code="")
    except Exception:
        return "text"


def show_tool_request(name, args, con=None):
    """Show what the agent wants to run or change, in a panel."""
    con = con or console
    title, body = tool_request_parts(name, args)
    con.print(Panel(body, title=f"[bold]{escape(requester_label())} wants to {title}[/]",
                    title_align="left", border_style="yellow", padding=(0, 1)))


def requester_label():
    """Who is asking for approval: 'SuperServe', or a helper like 'Helper 2 (worker)'."""
    from . import chat
    who = chat.requester()
    return who[0].upper() + who[1:] if who else "SuperServe"


def tool_request_parts(name, args):
    """(title, renderable) describing a tool call that needs approval."""
    if name == "bash":
        body = Syntax(str(args.get("command", "")), "bash", theme="monokai",
                      word_wrap=True, background_color="default")
        title = "run a command"
    elif name == "write":
        path = args.get("path", "")
        content = str(args.get("content", ""))
        lines = content.splitlines()
        shown = "\n".join(lines[:40])
        more = f"\n… {len(lines) - 40} more lines" if len(lines) > 40 else ""
        body = Group(
            Text(f"{short_path(path)}  ({len(lines)} line{'' if len(lines) == 1 else 's'})",
                 style="bold"),
            Syntax(shown, _lexer_for(path), theme="monokai", line_numbers=True,
                   word_wrap=True, background_color="default"),
            Text(more, style="dim"),
        )
        exists = Path(os.path.expanduser(str(path))).exists()
        title = "overwrite a file" if exists else "create a file"
    elif name == "edit":
        path = args.get("path", "")
        diff = "\n".join(difflib.unified_diff(
            str(args.get("old_text", "")).splitlines(),
            str(args.get("new_text", "")).splitlines(),
            lineterm="", n=2))
        diff = "\n".join(l for l in diff.splitlines() if not l.startswith(("---", "+++", "@@")))
        body = Group(Text(short_path(path), style="bold"),
                     Syntax(diff or "(no change)", "diff", theme="monokai",
                            word_wrap=True, background_color="default"))
        title = "edit a file"
    elif name == "open_url":
        body = Group(Text(str(args.get("url", "")), style="bold"),
                     Text("This address wasn't in your messages or in search results.",
                          style="dim"))
        title = "open a web page"
    else:
        body = Text(f"{name} {args}")
        title = name
    return title, body


def ask_permission(con=None):
    """Ask y / n / a. Returns the raw answer (lower-cased)."""
    con = con or console
    with _echo_restored():
        return con.input("  [bold]Allow?[/] [green]y[/]es / [red]n[/]o / "
                         "[cyan]a[/]lways this session [dim](Enter = no)[/] › ")


# ---------------------------------------------------------------------------
# Asking the user questions (inline chat)
# ---------------------------------------------------------------------------

def _question_panel(q, number, total):
    body = Text(q["question"], style="bold")
    body.append("\n")
    for i, opt in enumerate(q["options"], 1):
        body.append(f"\n  {i}. ", style=ACCENT)
        body.append(opt["label"], style="bold")
        if opt["description"]:
            body.append(f"  {opt['description']}", style="dim")
    body.append("\n\n")
    if q["options"]:
        how = ("Pick one or more: numbers separated by commas (e.g. 1,3)" if q["multi"]
               else "Pick a number")
        body.append(how + ", or type your own answer. Enter on its own skips.", style="dim")
    else:
        body.append("Type your answer. Enter on its own skips.", style="dim")
    title = f"[bold]{q['header']}[/]  [dim]question {number} of {total}[/]"
    return Panel(body, title=title, title_align="left", border_style=ACCENT, padding=(0, 1))


def parse_answer(q, raw):
    """'2' / '1,3' pick options; anything else is the user's own answer.
    Returns {"selected": [...], "own": str}, None to skip, or raises ValueError."""
    raw = raw.strip()
    if not raw:
        return None
    pieces = [p.strip() for p in raw.replace(" ", ",").split(",") if p.strip()]
    if q["options"] and pieces and all(p.isdigit() for p in pieces):
        picks = []
        for p in pieces:
            n = int(p)
            if not 1 <= n <= len(q["options"]):
                raise ValueError(f"pick a number from 1 to {len(q['options'])}")
            label = q["options"][n - 1]["label"]
            if label not in picks:
                picks.append(label)
        if len(picks) > 1 and not q["multi"]:
            raise ValueError("this question takes one answer")
        return {"selected": picks, "own": ""}
    return {"selected": [], "own": raw}


def review_table(questions, answers):
    """The answers so far, one row per question (the review step)."""
    from . import tools
    table = Table(box=None, padding=(0, 2), show_header=False)
    table.add_column(style=ACCENT, no_wrap=True)
    table.add_column(style="bold", no_wrap=True)
    table.add_column()
    for i, (q, a) in enumerate(zip(questions, answers), 1):
        text = tools.answer_text(q, a)
        table.add_row(str(i), Text(q["header"]),
                      Text(text) if text else Text("(skipped)", style="yellow"))
    return table


def ask_questions(questions, con=None, input_fn=None):
    """Ask ask_user questions one at a time, then show a review step where any
    answer can be changed. Returns the answers, or None if the user cancels."""
    con = con or console
    read = input_fn or (lambda prompt: con.input(prompt))
    answers = [None] * len(questions)

    def ask_one(i):
        con.print(_question_panel(questions[i], i + 1, len(questions)))
        while True:
            raw = read("  [bold cyan]›[/] ")
            try:
                answers[i] = parse_answer(questions[i], raw)
                return
            except ValueError as e:
                con.print(f"  [red]{e}[/]")

    try:
        with _echo_restored():
            for i in range(len(questions)):
                ask_one(i)
            while True:
                con.print(Panel(review_table(questions, answers),
                                title="[bold]Review your answers[/]", title_align="left",
                                border_style="green", padding=(0, 1)))
                raw = read("  [bold]Enter[/] to send · a [cyan]number[/] to change that answer · "
                           "[red]c[/] to cancel › ").strip().lower()
                if not raw:
                    return answers
                if raw in ("c", "cancel", "q"):
                    return None
                if raw.isdigit() and 1 <= int(raw) <= len(questions):
                    ask_one(int(raw) - 1)
                else:
                    con.print(f"  [red]type a number from 1 to {len(questions)}, "
                              "press Enter, or c[/]")
    except (EOFError, KeyboardInterrupt):
        con.print("  [dim]questions closed[/]")
        return None


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

SLASH_COMMANDS = {
    "/help": "show commands and keys",
    "/model": "show or switch the model: /model [name]",
    "/auto": "toggle asking before commands and file changes",
    "/limits": "tool limits for this chat: /limits off lifts them, /limits on restores",
    "/forcestop": "stop the model now and free its memory (also Ctrl+K / Esc twice)",
    "/transparent": "full screen: let the terminal's background show through (on / off)",
    "/animations": "moving lines, spinners, fades and pulses (on / off)",
    "/accel": "accelerated generation: /accel [regular|accelerated|turbo|workflows]",
    "/ref": "add an image from the clipboard (or paste it with Ctrl+V): /ref [file|clear|list]",
    "/clear": "start a fresh conversation",
    "/sessions": "list saved conversations",
    "/resume": "continue a saved conversation: /resume <id>",
    "/exit": "leave (or Ctrl+D)",
}


def make_prompt(history_file, toolbar, add_images=None):
    """A prompt_toolkit session with history, slash-command completion and
    Alt+Enter for a new line. `toolbar` is a callable returning the bottom
    toolbar text. `add_images(paths)` (paths, or None for the clipboard)
    adds references and returns (added anything, lines to print): with it,
    Ctrl+V pastes an image, and pasted image files become references."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings

    class SlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if not text.startswith("/") or " " in text:
                return
            for cmd, desc in SLASH_COMMANDS.items():
                if cmd.startswith(text):
                    yield Completion(cmd, start_position=-len(text), display_meta=desc)

    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    if add_images is not None:
        from prompt_toolkit.application import run_in_terminal
        from prompt_toolkit.keys import Keys

        def say(lines):
            if lines:
                run_in_terminal(lambda: [console.print(line) for line in lines])

        @kb.add("c-v")
        def _paste(event):
            added, lines = add_images(None)
            if not added:
                from . import references
                text = references.clipboard_text()
                if text:
                    event.current_buffer.insert_text(text.replace("\r\n", "\n"))
                    return
            say(lines)

        @kb.add(Keys.BracketedPaste)
        def _bracketed(event):
            from . import references
            data = event.data.replace("\r\n", "\n").replace("\r", "\n")
            paths = references.image_paths(data)
            if paths or not data.strip():
                say(add_images(paths)[1])
                return
            event.current_buffer.insert_text(data)

    Path(history_file).parent.mkdir(parents=True, exist_ok=True)
    return PromptSession(
        history=FileHistory(str(history_file)),
        auto_suggest=AutoSuggestFromHistory(),
        completer=SlashCompleter(),
        complete_while_typing=True,
        key_bindings=kb,
        bottom_toolbar=toolbar,
        prompt_continuation=lambda width, line_number, soft_wrap: "  ",
    )


PROMPT_MESSAGE = [("ansicyan bold", "› ")]


def welcome(model, cwd, auto_approve, resumed=None):
    title = Text.assemble(("✦ SuperServe", f"bold {ACCENT}"), ("  local coding agent", "dim"))
    info = Text.assemble(
        ("model  ", "dim"), (model, "bold"), "\n",
        ("folder ", "dim"), short_path(cwd),
    )
    if resumed:
        info.append("\n")
        info.append("resumed ", style="dim")
        info.append(f"{resumed['title']}  ({resumed['id']})")
    tips = Text("Enter to send · Alt+Enter new line · ↑ history · /help · Ctrl+D to quit",
                style="dim")
    body = [title, info, tips]
    if auto_approve:
        body.append(Text("auto-approve is on: commands and file changes run without asking",
                         style="yellow"))
    console.print(Panel(Group(*body), border_style=ACCENT, padding=(0, 1), expand=False))


def print_help():
    console.print(help_renderable())


def help_renderable(keys=None):
    """The chat's commands and keys. `keys` overrides the key list."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style=f"bold {ACCENT}")
    table.add_column()
    for cmd, desc in SLASH_COMMANDS.items():
        table.add_row(cmd, Text(desc))  # Text: show [name] literally, not as markup
    table.add_row("", "")
    keys = keys or (("Enter", "send"), ("Alt+Enter", "new line"),
                    ("↑ / ↓", "previous / next message"),
                    ("Ctrl+C", "stop the current reply, or clear the line"),
                    ("Ctrl+V", "paste: an image on the clipboard becomes a reference"),
                    ("Ctrl+D", "quit"))
    for key, desc in keys:
        table.add_row(Text(key, style="bold"), desc)
    return Padding(table, (0, 0, 0, 2))


def sessions_table(sessions, current_cwd=None, width=None, on_id=None):
    """Saved sessions as a table. `on_id(id)` gives an action to run when an
    id is clicked (in the full-screen chat). Widths are worked out here because rich
    otherwise squeezes short columns (like the turn count) to nothing on a
    narrow terminal: id, date and count always show in full, and the folder
    and first message share what is left, cut short with … if needed."""
    width = width or console.width
    rows = []
    for s in sessions:
        updated = time.strftime("%b %d %H:%M", time.localtime(s.get("updated", 0)))
        folder = "." if current_cwd and s.get("cwd") == str(current_cwd) else short_path(s.get("cwd", ""))
        rows.append((s["id"], updated, str(s.get("turns", 0)), folder, s.get("title", "")))
    id_w = max([len("id")] + [len(r[0]) for r in rows])
    fixed = id_w + 12 + 5 + 2 * 4  # three fixed columns plus the gaps between all five
    rest = max(width - fixed, 20)
    folder_w = min(max([len("folder")] + [len(r[3]) for r in rows]), max(rest // 3, 6))
    title_w = max(rest - folder_w, 10)

    table = Table(box=None, padding=(0, 1), pad_edge=False, header_style="dim")
    table.add_column("id", style=ACCENT, no_wrap=True, width=id_w)
    table.add_column("updated", no_wrap=True, width=12)
    table.add_column("turns", justify="right", no_wrap=True, width=5)
    table.add_column("folder", style="dim", no_wrap=True, overflow="ellipsis", width=folder_w)
    table.add_column("first message", no_wrap=True, overflow="ellipsis", width=title_w)
    for r in rows:
        cells = [Text(cell) for cell in r]  # titles are user text, not markup
        if on_id and re.fullmatch(r"[\w.-]+", r[0]):
            from rich.style import Style
            cells[0].stylize(Style(meta={"@click": on_id(r[0])}, underline=True))
        table.add_row(*cells)
    return table


# ---------------------------------------------------------------------------
# Speed, context and hardware details
# ---------------------------------------------------------------------------

def fmt_tokens(n):
    """1234 -> '1.2k'."""
    if n is None:
        return "?"
    return f"{n / 1000:.1f}k" if n >= 1000 else str(int(n))


def fmt_seconds(sec):
    if sec is None:
        return "?"
    if sec < 10:
        return f"{sec:.1f}s"
    if sec < 60:
        return f"{sec:.0f}s"
    return f"{int(sec // 60)}m {int(sec % 60):02d}s"


def fmt_bytes(n):
    if not n:
        return "0"
    gb = n / 1024 ** 3
    return f"{gb:.1f} GB" if gb >= 1 else f"{n / 1024 ** 2:.0f} MB"


def context_level(used, window):
    """'ok', 'warn' (over 75%) or 'full' (over 95%: older text is being cut)."""
    if not used or not window:
        return "ok"
    share = used / window
    return "full" if share > 0.95 else "warn" if share > 0.75 else "ok"


def context_bar(used, window, width=10):
    """A small meter like ▰▰▰▰▱▱▱▱▱▱ 41% coloured by how full it is."""
    if not used or not window:
        return Text("context ?", style="dim")
    share = min(used / window, 1.0)
    filled = round(share * width)
    style = {"ok": "green", "warn": "yellow", "full": "red"}[context_level(used, window)]
    t = Text("▰" * filled, style=style)
    t.append("▱" * (width - filled), style="dim")
    t.append(f" {share:.0%}", style=style)
    return t


def stats_line(stats, runtime=None):
    """One dim line under a reply: time, speed, tokens, context use."""
    if not stats or not stats.get("seconds"):
        return None
    parts = [f"⏱ {fmt_seconds(stats['seconds'])}"]
    if stats.get("tokens_per_second"):
        parts.append(f"{stats['tokens_per_second']:.1f} tok/s")
    if stats.get("completion_tokens"):
        parts.append(f"{fmt_tokens(stats['completion_tokens'])} tokens")
    t = Text("  " + " · ".join(parts), style="dim")
    window = (runtime or {}).get("context_length")
    used = stats.get("context_tokens")
    if used and window:
        t.append(" · context ", style="dim")
        t.append_text(context_bar(used, window, width=8))
        t.append(f" {fmt_tokens(used)}/{fmt_tokens(window)}", style="dim")
        if context_level(used, window) == "full":
            t.append("  older messages no longer fit", style="red")
    return t


# ---------------------------------------------------------------------------
# Top-level help
# ---------------------------------------------------------------------------

HELP_SECTIONS = [
    ("Chat", [
        ("superserve", "chat with the agent in this folder (full screen)"),
        ("chat -c", "continue the last chat in this folder"),
        ("chat -r <id>", "resume a saved chat (see `sessions`)"),
        ('ask "<question>"', "one question, answer printed; pipe input in with |"),
    ]),
    ("Server", [
        ("up / down", "start / stop the model server and the pi proxy"),
        ("status", "what is running and installed"),
        ("force-stop", "stop every model right away and free its memory"),
        ("doctor", "check the whole setup and suggest fixes"),
        ("update", "update SuperServe (--check: only see if there's one)"),
    ]),
    ("Models", [
        ("models", "list downloaded models"),
        ("models pull <name>", "download a model (also hf.co/<user>/<repo>)"),
        ("models search <words>", "find models on Hugging Face"),
        ("models rm <name>", "delete a model to free disk space"),
        ("models rename <old> <new>", "give a model another name"),
        ("models use <name>", "make a model the default (e.g. openai/gpt-5)"),
        ("models cloud <provider>", "list a cloud provider's models"),
        ("keys set <provider>", "save an API key for cloud models; keys lists them"),
        ("providers add <name> <url>", "add any OpenAI-compatible service (or local server)"),
    ]),
    ("Sessions & settings", [
        ("sessions", "list saved chats"),
        ("config", "show settings;  config set <key> <value>"),
    ]),
    ("Setup & pi", [
        ("setup", "install Ollama, download the models, set up pi"),
        ("pi install", "point the pi coding agent at SuperServe"),
        ("proxy start / stop", "the tool-call proxy pi talks to"),
    ]),
]


def print_main_help(version):
    console.print(Text.assemble(("✦ SuperServe", f"bold {ACCENT}"), f" {version}",
                                ("  local, zero-cost AI coding agent", "dim")))
    console.print()
    console.print(Text.assemble(("Usage: ", "bold"), "superserve ", ("[command] [options]", "dim")))
    for title, rows in HELP_SECTIONS:
        console.print()
        console.print(Text(title, style="bold"))
        table = Table.grid(padding=(0, 3))
        table.add_column(style=ACCENT, min_width=22)
        table.add_column()
        for cmd, desc in rows:
            table.add_row(Text(cmd), Text(desc))
        console.print(Padding(table, (0, 0, 0, 2)))
    console.print()
    console.print(Text("Options for chat and ask", style="bold"))
    table = Table.grid(padding=(0, 3))
    table.add_column(style=ACCENT, min_width=22)
    table.add_column()
    table.add_row("-m, --model <name>", "use this model instead of the default")
    table.add_row("-y, --yes", "run commands and file changes without asking")
    table.add_row("--inline", "chat scrolling in the terminal instead of full screen")
    console.print(Padding(table, (0, 0, 0, 2)))
    console.print()
    console.print(Text("Run `superserve <command> -h` for a command's options.", style="dim"))


# ---------------------------------------------------------------------------
# Status output
# ---------------------------------------------------------------------------

def check_row(table, ok, label, detail, fix=None):
    """Add a ✓ / ✗ / · row to a status table. ok may be True, False or None."""
    mark = {True: Text("✓", style="green"), False: Text("✗", style="red"),
            None: Text("·", style="dim")}[ok]
    detail_text = Text(detail)
    if fix and ok is False:
        detail_text.append(f"  → {fix}", style="yellow")
    table.add_row(mark, Text(label, style="bold"), detail_text)


def status_table():
    table = Table.grid(padding=(0, 2))
    table.add_column(width=1)
    table.add_column(min_width=14)
    table.add_column()
    return table
