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