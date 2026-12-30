"""Local tool execution for the standalone SuperServe agent.

These tools mirror pi's built-ins loosely: run a shell command, read/write
files, and list a directory. They are simple and safe-ish for a local tool;
use judgement about what you run.
"""

import atexit
import contextvars
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

# Fail-safe limits, consistent with a defensive local agent.
MAX_COMMAND_OUTPUT = 32_000          # chars of stdout captured per command
TIMEOUT_SECONDS = 120                # per command

# A chat with its limits lifted (/limits off) sets these for its own turns:
# {"timeout": seconds or None, "output": chars}. Helpers keep the defaults.
LIMITS = contextvars.ContextVar("tool_limits", default=None)


def command_limits():
    limits = LIMITS.get() or {}
    return (limits.get("timeout", TIMEOUT_SECONDS), limits.get("output", MAX_COMMAND_OUTPUT))


# ---------------------------------------------------------------------------
# Tool schema definitions (OpenAI function format) exposed to the model.
# ---------------------------------------------------------------------------
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return its stdout/stderr. "
                           "Use for running programs, compilation, tests, and anything "
                           "needing the system.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a text file and return its contents. A long file comes "
                           "in parts: read the rest with offset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer", "description": "max lines to read (optional)"},
                    "offset": {"type": "integer",
                               "description": "line to start at, counting from 1 (optional)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write text to a file, creating parent directories as needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit a file by replacing one exact snippet of text with new text. "
                           "old_text must appear exactly once in the file; include enough "
                           "surrounding lines to make it unique. Prefer this over write "
                           "when changing part of an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string", "description": "exact text to replace"},
                    "new_text": {"type": "string", "description": "replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ls",
            "description": "List directory contents.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
                "required": [],
            },
        },
    },
]


ASK_USER_DEFINITION = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Ask the user multiple-choice questions BEFORE you start writing code or "
            "files, whenever their request leaves open a choice that changes the result: "
            "which language, framework, library or database; what features to include; "
            "how something should behave; where files go. Requests like 'set up a "
            "project', 'make a backup script', 'write a web server' or 'add a database' "
            "leave such choices open, so ask first. Give 1-3 questions with 2-4 short "
            "options each; the user can also type their own answer. Don't ask when the "
            "request is already specific, or about things you can look up with the "
            "other tools."),
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "description": "1 to 4 questions",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "the full question"},
                            "header": {"type": "string",
                                       "description": "very short tab label, 1-2 words, "
                                                      "max 12 characters, e.g. 'Database'"},
                            "options": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": {"type": "string"},
                                        "description": {"type": "string"},
                                    },
                                    "required": ["label"],
                                },
                            },
                            "multi_select": {"type": "boolean",
                                             "description": "true if several options can be picked"},
                        },
                        "required": ["question", "header", "options"],
                    },
                },
            },
            "required": ["questions"],
        },
    },
}

TOOL_DEFINITIONS.append(ASK_USER_DEFINITION)


# ---------------------------------------------------------------------------
# ask_user: checking what the model sent, and reporting the answers back
# ---------------------------------------------------------------------------

MAX_QUESTIONS = 4
MAX_OPTIONS = 6


def normalize_questions(args):
    """Turn ask_user arguments into a clean list of questions:
    [{"question", "header", "options": [{"label", "description"}], "multi"}].

    Small models get nested JSON slightly wrong, so this accepts a single
    question at the top level, options given as plain strings, and a few
    alternative key names. Raises ValueError with a message for the model if
    there is nothing usable."""
    if not isinstance(args, dict):
        raise ValueError("ask_user needs an object with a 'questions' list")
    questions = args.get("questions")
    if questions is None and ("question" in args or "options" in args):
        questions = [args]
    if isinstance(questions, dict):
        questions = [questions]
    if isinstance(questions, str):
        questions = [{"question": questions}]
    if not isinstance(questions, list) or not questions:
        raise ValueError("ask_user needs a 'questions' list with 1 to 4 questions")

    clean = []
    for number, q in enumerate(questions[:MAX_QUESTIONS], 1):
        if isinstance(q, str):
            q = {"question": q}
        if not isinstance(q, dict):
            continue
        text = str(q.get("question") or q.get("text") or q.get("prompt") or "").strip()
        if not text:
            continue
        options = []
        for o in q.get("options") or q.get("choices") or []:
            if isinstance(o, dict):
                label = str(o.get("label") or o.get("text") or o.get("value") or "").strip()
                desc = str(o.get("description") or o.get("detail") or "").strip()
            else:
                label, desc = str(o).strip(), ""
            if label and label not in [x["label"] for x in options]:
                options.append({"label": label, "description": desc})
        header = str(q.get("header") or "").strip() or f"Question {number}"
        if len(header) > 16:
            header = header[:15] + "…"
        multi = q.get("multi_select", q.get("multiSelect", q.get("multiple", False)))
        clean.append({
            "question": text,
            "header": header,
            "options": options[:MAX_OPTIONS],
            "multi": bool(multi) if not isinstance(multi, str) else multi.lower() == "true",
        })
    if not clean:
        raise ValueError("each question needs a 'question' text (and ideally 2-4 'options')")
    return clean


_Q_NUMBERED = re.compile(r"^(\d+)[.)]\s+(.*)$")
_Q_BULLET = re.compile(r"^(?:[-*•+]|[a-zA-Z][.)])\s+(.*)$")
_Q_CHECKBOX = re.compile(r"^\[[ xX]?\]\s*")
_HEADER_SKIP = set("""which what who where when how would will do does did should shall
could can you your we i is are there any a an the to of for in on with like want prefer
kind sort type include use add have need make be it this that or and many much""".split())


def _plain(text):
    """A line of markdown without emphasis, heading marks or trailing colon."""
    text = re.sub(r"^#+\s*", "", text.strip())
    text = re.sub(r"(\*\*|__|`)", "", text)
    return text.strip().rstrip(":").strip()


def _short_header(question):
    """A tab label from a question: its first meaningful words, up to 16 chars."""
    words = [w for w in re.findall(r"[A-Za-z][\w+#.-]*", re.sub(r"\(.*?\)", "", question))
             if w.lower() not in _HEADER_SKIP]
    header = ""
    for w in words:
        joined = f"{header} {w}".strip()
        if len(joined) > 16:
            break
        header = joined
    return (header[:1].upper() + header[1:]) if header else ""


def questions_in_text(text):
    """Spot a reply that asks the user questions in plain text, which small
    models often write instead of calling ask_user, e.g.

        1. Which framework would you like to use?
           - [ ] None (plain JavaScript)
           - [ ] React

    Returns (intro, ask_user arguments) or None. To leave real answers alone,
    it needs 1-4 questions, at least one with two or more options, no code,
    and little text after the questions."""
    if not text or "```" in text:
        return None
    lines = text.splitlines()
    questions, intro, outro = [], [], []
    current = None  # (indent, question dict)
    for raw in lines:
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        line = raw.strip()
        num = _Q_NUMBERED.match(line)
        body = _plain(num.group(2) if num else line)
        bullet = _Q_BULLET.match(line)
        lead = ""
        if not num and not bullet and "?" in body and not body.endswith("?"):
            # "...would you like? Here are a few options:" - the question ends mid-line
            head, _, after = body.rpartition("?")
            if len(after) < 60 and line.rstrip().rstrip("*").endswith(":") or not after.strip():
                sentences = re.split(r"(?<=[.!?])\s+", head + "?")
                lead, body = " ".join(sentences[:-1]), sentences[-1]
        if body.endswith("?") and (num or line.startswith(("#", "**")) or not bullet) \
                and not (current and indent > current[0] and bullet):
            if lead and not questions:
                intro.append(lead)
            current = (indent, {"question": body, "options": []}, bool(num))
            questions.append(current[1])
            outro = []
            continue
        if current and (bullet or (num and (indent > current[0] or not current[2]))) \
                and not outro:
            label = _plain(_Q_CHECKBOX.sub("", _plain((bullet or num).group(
                1 if bullet else 2))))
            label = _Q_CHECKBOX.sub("", label).strip()
            desc = ""
            m = re.match(r"^(.{1,40}?)(?:\s+[-–—]|:)\s+(.+)$", label)
            if m:
                label, desc = m.group(1).strip(), m.group(2).strip()
            if label:
                current[1]["options"].append({"label": label, "description": desc})
            continue
        if questions:
            outro.append(line)
        else:
            intro.append(line)
    if not 1 <= len(questions) <= MAX_QUESTIONS:
        return None
    if not any(len(q["options"]) >= 2 for q in questions):
        return None
    if len(" ".join(outro)) > 300:
        return None
    for q in questions:
        q["header"] = _short_header(q["question"])
        q["options"] = q["options"][:MAX_OPTIONS]
    return " ".join(intro).strip(), {"questions": questions}


def answer_text(question, answer):
    """One question's answer as text: selected labels and/or the user's own words."""
    if not answer:
        return None
    parts = list(answer.get("selected") or [])
    own = (answer.get("own") or "").strip()
    if own:
        parts.append(f'"{own}" (their own words)')
    return ", ".join(parts) if parts else None


def format_answers(questions, answers, can_ask=True):
    """The tool result the model sees. answers: one {"selected": [...],
    "own": str} per question, or None if the user dismissed the questions."""
    if not can_ask:
        return ("The user can't be asked right now (no terminal). Continue with "
                "sensible defaults and say briefly which ones you assumed.")
    if answers is None:
        return ("The user closed the questions without answering. Continue with "
                "sensible defaults and say briefly which ones you assumed, or ask in "
                "plain text if you really can't continue.")
    lines = ["The user answered:"]
    for q, a in zip(questions, answers):
        text = answer_text(q, a)
        lines.append(f"- {q['header']}: {text if text else '(skipped this question)'}")
    lines.append("Use these answers; don't ask the same thing again.")
    return "\n".join(lines)


# Tools that change the system or files. The agent asks before running these
# unless the user opted into auto-approval.
MUTATING_TOOLS = frozenset({"bash", "write", "edit"})
# What needs the user's OK: those, and opening a web page that neither the user
# nor a search result mentioned (the agent passes that as "open_url").
ASK_FIRST = MUTATING_TOOLS | {"open_url"}

WEB_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the internet: documentation, Stack Overflow, Wikipedia. Use "
                           "it for things you don't know or that may have changed (library "
                           "versions, APIs, error messages). Returns titles, links and "
                           "snippets; read a result with web_fetch.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "what to look for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Read a web page as text (long pages come in pieces: pass the "
                           "offset it gives you to read on).",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"},
                               "offset": {"type": "integer", "description": "where to continue"}},
                "required": ["url"],
            },
        },
    },
]


def web_enabled():
    try:
        from . import config
        return bool(config.get("web"))
    except Exception:
        return True


def get_tool_definitions(web=None):
    """Return the list of tool schemas to hand to the model."""
    if web is None:
        web = web_enabled()
    return TOOL_DEFINITIONS + (WEB_TOOL_DEFINITIONS if web else [])


# Names small models sometimes use for these tools, and for their arguments.
TOOL_ALIASES = {
    "run": "bash", "shell": "bash", "execute": "bash", "exec": "bash", "terminal": "bash",
    "cmd": "bash", "run_command": "bash", "run_shell": "bash", "command": "bash",
    "read_file": "read", "cat": "read", "open": "read", "open_file": "read", "view": "read",
    "write_file": "write", "create_file": "write", "save_file": "write",
    "edit_file": "edit", "replace": "edit", "str_replace": "edit",
    "replace_in_file": "edit", "modify": "edit", "patch": "edit",
    "list": "ls", "list_files": "ls", "list_dir": "ls", "dir": "ls",
    "search": "web_search", "websearch": "web_search", "search_web": "web_search",
    "google": "web_search", "internet_search": "web_search", "browser_search": "web_search",
    "fetch": "web_fetch", "webfetch": "web_fetch", "fetch_url": "web_fetch",
    "get_url": "web_fetch", "browse": "web_fetch", "open_url": "web_fetch",
    "read_url": "web_fetch", "visit": "web_fetch",
}
ARG_ALIASES = {
    "edit": {"old": "old_text", "old_str": "old_text", "old_string": "old_text",
             "search": "old_text", "find": "old_text", "original": "old_text",
             "new": "new_text", "new_str": "new_text", "new_string": "new_text",
             "replace": "new_text", "replacement": "new_text",
             "file": "path", "file_path": "path", "filename": "path"},
    "write": {"text": "content", "contents": "content", "data": "content",
              "file": "path", "file_path": "path", "filename": "path"},
    "read": {"file": "path", "file_path": "path", "filename": "path"},
    "ls": {"dir": "path", "directory": "path", "folder": "path"},
    "bash": {"cmd": "command", "script": "command", "code": "command"},
    "web_search": {"q": "query", "search": "query", "text": "query", "keywords": "query"},
    "web_fetch": {"link": "url", "href": "url", "website": "url", "page": "url", "address": "url"},
}


def canonical(name, args):
    """Map a tool name and argument names a model made up onto the real ones."""
    name = TOOL_ALIASES.get(name, name)
    if isinstance(args, dict):
        aliases = ARG_ALIASES.get(name, {})
        args = {(aliases[k] if k in aliases and aliases[k] not in args else k): v
                for k, v in args.items()}
    return name, args


def run_tool(name, arguments, cancel=None):
    """Execute a tool by name with its arguments dict. Returns (ok, text_output).
    A command stops when `cancel` (a chat.Cancel) is set: KeyboardInterrupt."""
    name, arguments = canonical(name, arguments)
    try:
        if name == "bash":
            return True, _bash(arguments, cancel)
        if name == "read":
            return True, _read(arguments)
        if name == "write":
            return True, _write(arguments)
        if name == "edit":
            return True, _edit(arguments)
        if name == "ls":
            return True, _ls(arguments)
        if name in ("web_search", "web_fetch"):
            from . import config, web
            if name == "web_fetch":
                return True, web.fetch_text(arguments)
            return True, web.search_text(arguments, config.get("search_url") or None,
                                         os.environ.get("BRAVE_API_KEY") or None)
        return False, f"Unknown tool: {name}"
    except Exception as e:
        return False, f"Tool '{name}' error: {e}"


# Commands run in their own session, without the terminal: a program that
# asks on the terminal itself (sudo's password, ssh, git credentials) would
# otherwise read the user's keys and mouse codes away from SuperServe, and the
# full-screen chat would get the leftovers as text. Now it fails at once.
SUDO_HINT = ("SuperServe can't type the user's password, so sudo only works for commands "
             "that need none. Don't retry with sudo: tell the user the exact command to "
             "run themselves.")
NO_TERMINAL_HINTS = (
    ("sudo: a password is required", SUDO_HINT),
    ("SuperServe doesn't run su", SUDO_HINT),
    ("a terminal is required", SUDO_HINT),
    ("doas: Authentication failed", SUDO_HINT),
    ("doas: a password is required", SUDO_HINT),
    ("terminal prompts disabled", "git can't ask for credentials here. Tell the user to "
     "set up an SSH key or credential helper, or to run the command themselves."),
)


# Commands get sudo and doas that never ask (-n): without a terminal they
# would still try the user's password through PAM, and every try counts as a
# failed login (pam_faillock locks the account after 3). With -n they stop
# before asking; rules that need no password still work.
_shims = {"dir": None}


def _shim_dir():
    d = _shims["dir"]
    if d and os.path.isdir(d):
        return d
    d = tempfile.mkdtemp(prefix="superserve-shims-")
    for name in ("sudo", "doas"):
        real = shutil.which(name)
        if real:
            _write_shim(d, name, f'exec {shlex.quote(real)} -n "$@"')
    # su has no way to not ask, and its tries count towards a lockout too.
    _write_shim(d, "su", 'echo "su: SuperServe doesn\'t run su (it would ask for a password)" >&2\n'
                         "exit 1")
    _shims["dir"] = d
    atexit.register(shutil.rmtree, d, True)
    return d


def _write_shim(d, name, body):
    path = os.path.join(d, name)
    with open(path, "w") as f:
        f.write(f"#!/bin/sh\n{body}\n")
    os.chmod(path, 0o755)


# The same programs by full path would get past the shims.
_FULL_PATH_LOGIN = re.compile(r"(?:^|[\s;&|(`$])(?:/usr)?(?:/local)?/s?bin/(su|sudo|doas)(?=$|[\s;&|)`])")


def _kill_group(proc):
    """Stop a command and everything it started."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()


def _finish_killed(proc):
    """Collect a killed command, without waiting forever: something it
    started may have left the process group and still hold its output open."""
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except (OSError, AttributeError):
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


CANCEL_CHECK = 0.2  # seconds between looks at the stop button while a command runs


def _bash(args, cancel=None):
    command = args.get("command", "")
    if not command.strip():
        return "Error: empty command."
    blocked = _FULL_PATH_LOGIN.search(command)
    if blocked:
        return (f"Error: not run: {blocked.group(1)} by its full path could ask for the "
                f"user's password. Use plain sudo (it works when no password is needed), "
                f"or tell the user the exact command to run themselves.")
    timeout, max_output = command_limits()
    env = {**os.environ, "PYTHONUNBUFFERED": "1",
           # No one can answer prompts: CI=1 makes npm, ng, create-* etc. use
           # defaults, and git fails instead of asking for a password.
           "CI": "1", "GIT_TERMINAL_PROMPT": "0",
           "PATH": _shim_dir() + os.pathsep + os.environ.get("PATH", "")}
    try:
        proc = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                encoding="utf-8", errors="replace",  # any bytes at all
                                cwd=os.getcwd(), env=env, start_new_session=True)
    except (FileNotFoundError, NotADirectoryError) as e:
        return f"Error: {e}"
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        while True:
            wait = CANCEL_CHECK if cancel is not None else None
            if deadline is not None:
                left = max(deadline - time.monotonic(), 0)
                wait = left if wait is None else min(wait, left)
            try:
                stdout, stderr = proc.communicate(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                if deadline is not None and time.monotonic() >= deadline:
                    raise
                if cancel is not None and cancel.is_set():
                    raise KeyboardInterrupt from None  # Esc: stop it now
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        _finish_killed(proc)
        return f"Error: command timed out after {timeout}s."
    except BaseException:  # Esc, Ctrl+C, or the chat closing: don't leave it running
        _kill_group(proc)
        _finish_killed(proc)
        raise
    out = (stdout or "") + (stderr or "")
    if len(out) > max_output:
        out = out[:max_output] + f"\n... (output truncated, {len(out) - max_output} chars omitted)"
    for sign, hint in NO_TERMINAL_HINTS:
        if sign in out:
            out += f"\n({hint})"
            break
    if out and proc.returncode:
        out += f"\n(exit code {proc.returncode})"  # so a failure is clear from the result
    return out or f"(exit code {proc.returncode})"


def _whole(value):
    """A whole number from a model's argument ("10" counts too), else None."""
    try:
        return int(str(value).strip()) if value is not None and str(value).strip() else None
    except ValueError:
        return None


def _read(args):
    path = os.path.expanduser(args.get("path", ""))
    limit, offset = _whole(args.get("limit")), _whole(args.get("offset"))
    p = Path(path)
    if not p.exists():
        return f"Error: no such file: {path}"
    if not p.is_file():
        return f"Error: not a file: {path}"
    try:
        data = p.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"Error reading {path}: {e}"
    lines = data.splitlines()
    first = offset - 1 if isinstance(offset, int) and offset > 1 else 0
    if first >= len(lines) and lines:
        return f"Error: {path} has only {len(lines)} lines."
    if isinstance(limit, int) and limit < 0 and not first:
        first = max(len(lines) + limit, 0)  # the last lines
        limit = None
    end = first + limit if isinstance(limit, int) and limit > 0 else len(lines)
    budget = command_limits()[1]  # like a command's output: one file can't fill the context
    shown, size = [], 0
    for line in lines[first:end]:
        size += len(line) + 1
        if size > budget and shown:
            break
        shown.append(line[:budget])
    data = "\n".join(shown)
    stop = first + len(shown)
    if stop < end:
        data += (f"\n...(stopped at line {stop} of {len(lines)}: too long to read at once. "
                 f"Read on with offset={stop + 1}, or look for the part you need with grep)")
    elif stop < len(lines):
        data += f"\n...(truncated, {len(lines) - stop} more lines)"
    return f"{path}:\n{data}"


def _meaningful(text):
    """The lines of text with real content, stripped."""
    return [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 3]


def _loss_note(old, new):
    """A note for the model when a change dropped much of what was there,
    which small models do when they mean to add something: they write only
    the new part over the file, or replace a block without keeping it."""
    before, after = _meaningful(old), _meaningful(new)
    keep = set(after)
    lost = [ln for ln in before if ln not in keep]
    if len(lost) < 5 or len(after) >= len(before) * 0.7:
        return ""
    sample = "; ".join(lost[:3])[:160]
    return (f"\nNote: {len(lost)} lines that were there before are gone now (e.g. {sample}). "
            "If you only meant to add or change part of it, put them back.")


def _read_raw(p):
    """(text with \n line ends, whether the file uses \r\n). Read without
    newline translation, so the file's own line ends can be put back."""
    with open(p, encoding="utf-8", newline="") as f:
        raw = f.read()
    crlf = raw.count("\r\n") > raw.count("\n") - raw.count("\r\n")
    return (raw.replace("\r\n", "\n") if crlf else raw), crlf


def _write_raw(p, text, crlf):
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text.replace("\r\n", "\n").replace("\n", "\r\n") if crlf else text)


def _write(args):
    path = os.path.expanduser(args.get("path", ""))
    content = args.get("content", "")
    p = Path(path)
    try:
        before, crlf = _read_raw(p) if p.is_file() else ("", False)
    except (OSError, UnicodeDecodeError):
        before, crlf = "", False
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        _write_raw(p, content, crlf)
    except OSError as e:
        return f"Error writing {path}: {e}"
    lines = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
    return (f"Wrote {lines} lines ({len(content)} chars) to {path}. write replaces the "
            "whole file: to add to it later, use edit, or write the complete file again."
            + _loss_note(before, content))


def _edit(args):
    path = os.path.expanduser(args.get("path", ""))
    old = args.get("old_text", "")
    new = args.get("new_text", "")
    p = Path(path)
    if not p.is_file():
        return f"Error: no such file: {path}"
    if not old:
        return "Error: old_text is empty. Use write to create a file."
    if old == new:
        return ("Error: new_text is the same as old_text, so nothing would change. Put "
                "the changed text in new_text.")
    try:
        data, crlf = _read_raw(p)
    except (OSError, UnicodeDecodeError) as e:
        return f"Error reading {path}: {e}"
    old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
    count = data.count(old)
    note = ""
    if count == 1:
        start = data.index(old)
        end = start + len(old)
    elif count > 1:
        return (f"Error: old_text appears {count} times in {path}. Include more "
                "surrounding lines so it matches exactly once.")
    else:
        span = _loose_match(data, old)
        if span is None and "\\n" in old and "\n" not in old:
            # Escaped twice: a literal backslash-n where a newline was meant.
            def unescape(t):
                return t.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
            old, new = unescape(old), unescape(new)
            if data.count(old) == 1:
                span = (data.index(old), data.index(old) + len(old), "exact")
            else:
                span = _loose_match(data, old)
        if span is None:
            return (f"Error: old_text not found in {path}. Copy it exactly from the "
                    "file; the closest lines are:\n" + _closest_lines(data, old))
        if span == "many":
            return (f"Error: old_text matches several places in {path} (ignoring "
                    "whitespace). Include more surrounding lines.")
        start, end, how = span
        new = _reindent(new, old, data[start:end]) if how == "indent" else new
        note = "" if how == "exact" else " (matched ignoring whitespace differences)"
    updated = data[:start] + new + data[end:]
    try:
        _write_raw(p, updated, crlf)
    except OSError as e:
        return f"Error writing {path}: {e}"
    first = data.count("\n", 0, start)
    return (f"Edited {path}{note}. The changed part now reads:\n"
            + _numbered(updated, first - 2, first + new.count("\n") + 3)
            + _loss_note(data[start:end], new))


def _numbered(text, first, last):
    """Lines first..last (0-based, clamped) with 1-based line numbers."""
    lines = text.split("\n")
    first, last = max(first, 0), min(last, len(lines) - 1)
    return "\n".join(f"{i + 1:4}| {lines[i]}" for i in range(first, last + 1))


def _line_spans(text):
    """[(start, end, line)] for each line of text, end excluding the newline."""
    spans, pos = [], 0
    for line in text.split("\n"):
        spans.append((pos, pos + len(line), line))
        pos += len(line) + 1
    return spans


def _loose_match(data, old):
    """Find old in data ignoring blank lines and trailing spaces, then also
    indentation. Returns (start, end, how), "many", or None."""
    file_lines = [(a, b, l) for a, b, l in _line_spans(data) if l.strip()]
    want = [l for l in old.split("\n") if l.strip()]
    if not want:
        return None
    for how, norm in (("trailing", str.rstrip), ("indent", str.strip)):
        target = [norm(l) for l in want]
        keys = [norm(l) for _, _, l in file_lines]
        hits = [i for i in range(len(keys) - len(target) + 1)
                if keys[i:i + len(target)] == target]
        if len(hits) == 1:
            i = hits[0]
            start = file_lines[i][0]
            end = file_lines[i + len(target) - 1][1]
            return start, end, how
        if len(hits) > 1:
            return "many"
    return None


def _reindent(new, old, matched):
    """Shift new_text by the indentation difference between what the model
    wrote and what the file has (for an indentation-insensitive match)."""
    def indent(text):
        for l in text.split("\n"):
            if l.strip():
                return len(l) - len(l.lstrip())
        return 0
    delta = indent(matched) - indent(old)
    if delta == 0:
        return new
    out = []
    for l in new.split("\n"):
        if delta > 0:
            out.append(" " * delta + l if l.strip() else l)
        else:
            cut = min(-delta, len(l) - len(l.lstrip()))
            out.append(l[cut:])
    return "\n".join(out)


def _closest_lines(data, old):
    """Numbered lines of the file most like the first line of old_text."""
    import difflib
    lines = data.split("\n")
    probe = next((l.strip() for l in old.split("\n") if l.strip()), "")
    scored = sorted(range(len(lines)),
                    key=lambda i: difflib.SequenceMatcher(None, lines[i].strip(), probe).ratio(),
                    reverse=True)
    best = scored[0] if scored else 0
    return _numbered(data, best - 2, best + max(old.count("\n"), 1) + 2)


def _ls(args):
    path = os.path.expanduser(args.get("path", "."))
    p = Path(path)
    if not p.exists():
        return f"Error: no such directory: {path}"
    try:
        entries = sorted(p.iterdir(), key=lambda e: (e.is_dir(), e.name.lower()))
    except OSError as e:
        return f"Error listing {path}: {e}"
    lines = []
    for e in entries:
        suffix = "/" if e.is_dir() else ""
        lines.append(f"{e.name}{suffix}")
    return f"{path} ({len(entries)} entries):\n" + "\n".join(lines) if lines else f"{path} is empty"