"""Local tool execution for the standalone SuperServe agent.

These tools mirror pi's built-ins loosely: run a shell command, read/write
files, and list a directory. They are simple and safe-ish for a local tool;
use judgement about what you run.
"""

import os
import subprocess
from pathlib import Path

# Fail-safe limits, consistent with a defensive local agent.
MAX_COMMAND_OUTPUT = 32_000          # chars of stdout captured per command
TIMEOUT_SECONDS = 120                # per command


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
            "description": "Read a text file and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer", "description": "max lines to read (optional)"},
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


def get_tool_definitions():
    """Return the list of tool schemas to hand to the model."""
    return TOOL_DEFINITIONS


def run_tool(name, arguments):
    """Execute a tool by name with its arguments dict. Returns (ok, text_output)."""
    try:
        if name == "bash":
            return True, _bash(arguments)
        if name == "read":
            return True, _read(arguments)
        if name == "write":
            return True, _write(arguments)
        if name == "edit":
            return True, _edit(arguments)
        if name == "ls":
            return True, _ls(arguments)
        return False, f"Unknown tool: {name}"
    except Exception as e:
        return False, f"Tool '{name}' error: {e}"


def _bash(args):
    command = args.get("command", "")
    if not command.strip():
        return "Error: empty command."
    try:
        proc = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS, cwd=os.getcwd(),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except FileNotFoundError as e:
        return f"Error: {e}"
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {TIMEOUT_SECONDS}s."
    out = (proc.stdout or "") + (proc.stderr or "")
    if len(out) > MAX_COMMAND_OUTPUT:
        out = out[:MAX_COMMAND_OUTPUT] + f"\n... (output truncated, {len(out) - MAX_COMMAND_OUTPUT} chars omitted)"
    return out or f"(exit code {proc.returncode})"


def _read(args):
    path = os.path.expanduser(args.get("path", ""))
    limit = args.get("limit")
    p = Path(path)
    if not p.exists():
        return f"Error: no such file: {path}"
    if not p.is_file():
        return f"Error: not a file: {path}"
    try:
        data = p.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"Error reading {path}: {e}"
    if isinstance(limit, int) and limit != 0:
        lines = data.splitlines()
        if limit > 0:
            data = "\n".join(lines[:limit])
            if len(lines) > limit:
                data += f"\n...(truncated, {len(lines) - limit} more lines)"
        else:
            data = "\n".join(lines[limit:])
    return f"{path}:\n{data}"


def _write(args):
    path = os.path.expanduser(args.get("path", ""))
    content = args.get("content", "")
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    except OSError as e:
        return f"Error writing {path}: {e}"
    return f"Wrote {len(content)} chars to {path}"


def _edit(args):
    path = os.path.expanduser(args.get("path", ""))
    old = args.get("old_text", "")
    new = args.get("new_text", "")
    p = Path(path)
    if not p.is_file():
        return f"Error: no such file: {path}"
    if not old:
        return "Error: old_text is empty. Use write to create a file."
    try:
        data = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return f"Error reading {path}: {e}"
    count = data.count(old)
    if count == 0:
        return (f"Error: old_text not found in {path}. Read the file and copy the "
                "text exactly, including whitespace.")
    if count > 1:
        return (f"Error: old_text appears {count} times in {path}. Include more "
                "surrounding lines so it matches exactly once.")
    try:
        p.write_text(data.replace(old, new, 1), encoding="utf-8")
    except OSError as e:
        return f"Error writing {path}: {e}"
    return f"Edited {path}: replaced {len(old)} chars with {len(new)} chars"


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