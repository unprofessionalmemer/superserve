"""SuperServe settings and saved chat sessions.

Settings live in $XDG_CONFIG_HOME/superserve/config.json (normally
~/.config/superserve/config.json). Chat sessions and input history live in
$XDG_DATA_HOME/superserve (normally ~/.local/share/superserve). Paths are read
from the environment on every call so tests can point them elsewhere.
"""

import json
import os
import secrets
import time
from pathlib import Path

DEFAULT_MODEL = "ornith:9b"

# Known settings, their defaults, and a one-line description for `config show`.
SETTINGS = {
    "model": (DEFAULT_MODEL, "model used by chat and ask when -m is not given"),
    "auto_approve": (False, "run commands and file changes without asking"),
    "interface": ("fullscreen", "chat look: fullscreen, or inline (scrolls in the terminal)"),
    "context_length": (49152, "tokens the model can keep in view; more uses more memory "
                              "and can be slower (restart the server to apply)"),
    "accel": ("regular", "accelerated generation for new chats: regular (off), accelerated "
                         "(2 helpers at once) or turbo (4 at once)"),
    "helper_model": ("mimo-v2.6", "the model accelerated generation's helpers use"),
    "web": (True, "let the agent search the internet and read web pages"),
    "search_url": ("", "a SearXNG server for full web search, e.g. http://localhost:8888 "
                       "(empty: Stack Overflow, MDN, Wikipedia and DuckDuckGo answers)"),
    "vision_model": ("mimo-v2.6", "the model that reads references (images) for a model "
                     "that can't see"),
    "think": (True, "the model writes a short plan before acting, shown as its thinking "
                    "(a little slower)"),
    "animations": (True, "moving lines, spinners, fades and pulses in the chat (turn off for "
                         "less motion, or over a slow connection)"),
    "transparent": (False, "full-screen chat: let the terminal's own background (and its "
                           "transparency) show through"),
}

# Allowed range for whole-number settings.
INT_RANGES = {
    "context_length": (2048, 131072),
}

# Settings that only take certain values.
CHOICES = {
    "interface": ("fullscreen", "inline"),
    "accel": ("regular", "accelerated", "turbo"),
}


def config_dir():
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "superserve"


def data_dir():
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "superserve"


def config_path():
    return config_dir() / "config.json"


def sessions_dir():
    return data_dir() / "sessions"


def history_path():
    """Where the chat prompt keeps its input history (↑ / ↓)."""
    return data_dir() / "input_history"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def load():
    """Return all settings, with defaults filled in for anything unset."""
    values = {key: default for key, (default, _) in SETTINGS.items()}
    try:
        stored = json.loads(config_path().read_text())
        if isinstance(stored, dict):
            values.update({k: v for k, v in stored.items() if k in SETTINGS})
    except (OSError, json.JSONDecodeError):
        pass
    return values


def get(key):
    return load()[key]


def parse_value(key, raw):
    """Turn a command-line string into the right type for `key`."""
    if key not in SETTINGS:
        raise KeyError(f"unknown setting {key!r} (known: {', '.join(SETTINGS)})")
    default = SETTINGS[key][0]
    if isinstance(default, bool):
        lowered = str(raw).strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{key} must be true or false, not {raw!r}")
    if isinstance(default, int):
        text = str(raw).strip().lower().replace(",", "").replace("_", "")
        mult = 1024 if text.endswith("k") else 1
        try:
            number = int(text[:-1] if mult > 1 else text) * mult
        except ValueError:
            raise ValueError(f"{key} must be a whole number like 16384 or 16k, not {raw!r}")
        low, high = INT_RANGES.get(key, (None, None))
        if low is not None and not low <= number <= high:
            raise ValueError(f"{key} must be between {low:,} and {high:,}, not {number:,}")
        return number
    value = str(raw).strip()
    if key in CHOICES and value not in CHOICES[key]:
        raise ValueError(f"{key} must be one of: {', '.join(CHOICES[key])} (not {raw!r})")
    return value


def set_value(key, raw):
    """Validate and save one setting; returns the stored value."""
    value = parse_value(key, raw)
    path = config_path()
    try:
        stored = json.loads(path.read_text())
        if not isinstance(stored, dict):
            stored = {}
    except (OSError, json.JSONDecodeError):
        stored = {}
    stored[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, indent=2) + "\n")
    return value


# ---------------------------------------------------------------------------
# Input history (same file format as prompt_toolkit's FileHistory, so the
# inline and full-screen chats share it)
# ---------------------------------------------------------------------------

def load_input_history(path=None, limit=500):
    """Earlier chat inputs, oldest first."""
    path = Path(path or history_path())
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    entries, current = [], []
    for line in raw.splitlines():
        if line.startswith("+"):
            current.append(line[1:])
        elif current:
            entries.append("\n".join(current))
            current = []
    if current:
        entries.append("\n".join(current))
    return entries[-limit:]


def append_input_history(text, path=None):
    path = Path(path or history_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write("\n# " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        for line in text.split("\n"):
            f.write("+" + line + "\n")


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def new_session_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def _title(messages):
    for m in messages:
        if m.get("role") == "user" and m.get("content"):
            text = " ".join(str(m["content"]).split())
            return text if len(text) <= 60 else text[:57] + "..."
    return "(empty)"


def save_session(session_id, model, cwd, messages, extra=None):
    """Write a chat session to disk. The system prompt is not stored: it is
    rebuilt for the folder the session is resumed in."""
    convo = [m for m in messages if m.get("role") != "system"]
    if not any(m.get("role") == "user" for m in convo):
        return None  # nothing worth saving yet
    path = sessions_dir() / f"{session_id}.json"
    created = time.time()
    if path.exists():
        try:
            created = json.loads(path.read_text()).get("created", created)
        except (OSError, json.JSONDecodeError):
            pass
    record = {
        "id": session_id,
        "created": created,
        "updated": time.time(),
        "cwd": str(cwd),
        "model": model,
        "title": _title(convo),
        "messages": convo,
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)
    return path


def load_session(session_id):
    """Load a session by id (or unique id prefix). Raises KeyError if none."""
    matches = [p for p in sessions_dir().glob("*.json") if p.stem.startswith(session_id)]
    if not matches:
        raise KeyError(f"no session {session_id!r}")
    if len(matches) > 1:
        exact = [p for p in matches if p.stem == session_id]
        if not exact:
            raise KeyError(f"{session_id!r} matches {len(matches)} sessions; give more of the id")
        matches = exact
    return json.loads(matches[0].read_text())


def list_sessions(cwd=None, limit=None):
    """Saved sessions, most recently updated first; optionally only those
    started in `cwd`. Each entry is the session record without messages,
    plus a `turns` count."""
    out = []
    for p in sessions_dir().glob("*.json"):
        try:
            record = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if cwd is not None and record.get("cwd") != str(cwd):
            continue
        messages = record.pop("messages", [])
        record["turns"] = sum(1 for m in messages if m.get("role") == "user")
        out.append(record)
    out.sort(key=lambda r: r.get("updated", 0), reverse=True)
    return out[:limit] if limit else out


def latest_session(cwd):
    """The most recently updated session started in `cwd`, or None."""
    found = list_sessions(cwd=cwd, limit=1)
    return load_session(found[0]["id"]) if found else None
