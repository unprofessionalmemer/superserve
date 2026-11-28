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
    if limit and isinstance(limit, int) and limit > 0:
        lines = data.splitlines()
        data = "\n".join(lines[:limit]) + (f"\n...(truncated, {len(lines)-limit} more lines)" if len(lines) > limit else "")
        full = f"{path} ({len(data)} chars):\n{data}"
        return full
    elif limit and isinstance(limit, int) and limit < 0:
        lines = data.splitlines()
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