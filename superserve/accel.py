"""Accelerated generation (accelgen): hand work to helper agents that run in
parallel on a fast local model.

Salvaged from the accelerated-generation pi extension and rebuilt for a
single local GPU:

  * The main chat keeps its model (ornith:9b by default). Helpers run
    on a fast model (mimo-v2.6 by default) on a second Ollama
    server that can answer several requests at once.
  * An 8 GB GPU can't hold both models, so while helpers work the main model
    is unloaded, and the helper model is unloaded again when they finish.
  * Profiles: regular (off), accelerated (2 helpers at once, 8k context each)
    and turbo (4 at once, 4k context each).

The agent reaches all of this through the `accelgen` tool, which can run one
task, several tasks in parallel, a goal split into parallel tasks, a chain of
tasks, or a named multi-phase workflow.
"""

import ast
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

DEFAULT_HELPER_MODEL = "mimo-v2.6"

PROFILES = {
    "regular": {
        "label": "regular",
        "description": "no helpers: the agent does everything itself",
        "color": "#8a8a8a",
        "parallel": 0,
        "context": 0,
        "default_agent": None,
    },
    "accelerated": {
        "label": "accelerated",
        "description": "helpers on the fast model, 2 at a time, 8k context each",
        "color": "#e1b30a",
        "parallel": 2,
        "context": 8192,
        "default_agent": "worker",
    },
    "turbo": {
        "label": "turbo",
        "description": "4 helpers at a time, 4k context each: fastest, for small tasks",
        "color": "#e13e0a",
        "parallel": 4,
        "context": 4096,
        "default_agent": "sprinter",
    },
}
PROFILE_NAMES = tuple(PROFILES)


def profile(name):
    return PROFILES.get(name) or PROFILES["regular"]


def is_active(name):
    return profile(name)["parallel"] > 0


def helper_model():
    from . import config
    return config.get("helper_model") or DEFAULT_HELPER_MODEL


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

SUBAGENT_TOOLS = ("bash", "read", "write", "edit", "ls")
READ_ONLY = ("read", "ls", "bash")
# pi had separate grep/find tools; here those are done with bash.
TOOL_ALIASES = {"grep": "bash", "find": "bash"}

# Role prompts. Kept short and free of report templates: the 7B helper model
# tends to fill in a template straight away instead of doing the work first.
WORKER_PROMPT = """Your role: worker. Complete the task end to end with your tools.
- Read the files involved, then make the change with edit (or write for new files).
- Keep changes to the task; no unrelated refactors.
- Other helpers handle other parts of the job; don't wait for them.
- If you're blocked, stop and say what blocks you."""

SCOUT_PROMPT = """Your role: scout. Investigate the codebase for another agent who hasn't seen it. Don't change anything.
- Find the relevant code with ls and bash (grep, find), then read only the key parts.
- Report exact paths with line numbers, the few lines of code that matter, how the pieces fit together, and which file to start from."""

SPLITTER_PROMPT = """You split a goal into independent subtasks that can run in parallel. You do not do the work.

Rules:
- Output ONLY a JSON array of strings. No prose, no markdown fences, no keys.
- Each string is a self-contained task for a capable coding agent.
- Subtasks must be independent: none may depend on another's output. If one does, fold them into one task.
- Prefer 2 to 4 subtasks. Use 1 only if the goal is truly atomic.
- Each task names the files or modules involved and the expected result.
- Never include review, verification or "write a final answer" tasks.

Example output:
["Add input validation to the signup handler in src/auth/signup.py", "Add unit tests for the validation helpers in src/auth/validate.py"]"""

ARCHITECT_PROMPT = """Your role: architect. Plan a change before anyone writes code. Don't change anything.
- Read the code the goal touches first; never plan against imagined code.
- Give numbered steps, each naming exact files and how to check it's done.
- Say which steps can run at the same time and which must come first, and what could break."""

REVIEWER_PROMPT = """Your role: reviewer. Check a change you didn't write, and don't trust it. Don't change anything.
- Start from `git diff` and the files it touches, not the whole repository.
- Each finding: file:line, what breaks and when, and a suggested fix, ranked blocker, major, minor.
- Check edge cases and error handling before style. End with a verdict: ship, ship with fixes, or needs rework."""

DEBUGGER_PROMPT = """Your role: debugger. Find the root cause of a failure and fix it with the smallest change.
- Reproduce it first with a command or test, then narrow it down.
- Fix the cause, not the symptom, then re-run the reproduction.
- Don't guess: if you can't prove the cause, say what would settle it."""

SPRINTER_PROMPT = """Your role: sprinter. Finish the task in as few steps as possible.
- Read only the files the task names, then make the smallest change that does it with edit or write.
- No refactors, extras or unrequested tests. Run at most one narrow check.
- If you're blocked, stop and say so in one line."""

TRIAGE_PROMPT = """Your role: triage. The fastest possible look around. Don't change anything.
- Use bash (grep, find) first; open a file only when a match is unclear.
- Report just the exact paths and line numbers that matter, the command that would check a change, and the first thing to do."""

PATCHER_PROMPT = """Your role: patcher. Make a small, exact edit.
- Read the lines the task names and change only those with edit, keeping the surrounding style.
- No planning, refactoring or new dependencies."""


@dataclass
class Agent:
    name: str
    description: str
    prompt: str
    tools: tuple = None          # None = every helper tool
    model: str = None            # None = the helper model
    profiles: tuple = None       # None = every accelerated profile
    source: str = "built-in"
    path: str = None

    def tool_names(self):
        names = []
        for t in (self.tools or SUBAGENT_TOOLS):
            t = TOOL_ALIASES.get(t, t)
            if t in SUBAGENT_TOOLS and t not in names:
                names.append(t)
        return names or list(READ_ONLY)

    def available_in(self, profile_name):
        return is_active(profile_name) and (self.profiles is None
                                            or profile_name in self.profiles)


BUILTIN_AGENTS = [
    Agent("worker", "general-purpose helper that does one task end to end", WORKER_PROMPT),
    Agent("scout", "fast read-only recon that returns compressed context", SCOUT_PROMPT,
          tools=READ_ONLY),
    Agent("architect", "plans a change: work packages, order, risks (doesn't edit)",
          ARCHITECT_PROMPT, tools=READ_ONLY),
    Agent("reviewer", "adversarial review with file:line findings (doesn't edit)",
          REVIEWER_PROMPT, tools=READ_ONLY),
    Agent("debugger", "reproduces a bug, finds the root cause, applies a minimal fix",
          DEBUGGER_PROMPT),
    Agent("sprinter", "speed-first implementer: smallest change, terse report", SPRINTER_PROMPT),
    Agent("triage", "fastest recon: just the targets and the check commands", TRIAGE_PROMPT,
          tools=READ_ONLY),
    Agent("patcher", "surgical edits only, no planning or refactoring", PATCHER_PROMPT,
          tools=("read", "ls", "edit", "write")),
]
# Internal: turns a goal into a task list (not offered to the model as a helper).
SPLITTER = Agent("splitter", "splits a goal into parallel tasks", SPLITTER_PROMPT, tools=())


def user_agents_dir():
    from . import config
    return config.config_dir() / "agents"


def project_agents_dir(cwd):
    """The nearest .superserve/agents folder at or above cwd, or None."""
    here = Path(cwd).resolve()
    for d in (here, *here.parents):
        candidate = d / ".superserve" / "agents"
        if candidate.is_dir():
            return candidate
    return None


def _split_list(value):
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return [v.strip().strip("'\"") for v in value.split(",") if v.strip().strip("'\"")]


def parse_agent_file(text, source="user", path=None):
    """An Agent from a Markdown file with front matter, or None if it lacks a
    name or description:

        ---
        name: tester
        description: writes tests
        tools: read, write, bash
        model: qwen2.5-coder:7b
        profiles: [accelerated, turbo]
        ---
        System prompt...
    """
    m = re.match(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", text, re.S)
    if not m:
        return None
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.lstrip().startswith("#"):
            key, value = line.split(":", 1)
            meta[key.strip().lower()] = value.strip()
    name = meta.get("name", "").strip("'\"")
    description = meta.get("description", "").strip("'\"")
    if not name or not description:
        return None
    tools = tuple(_split_list(meta["tools"])) if meta.get("tools") else None
    # Listed profiles limit where it's offered: names that aren't profiles
    # (typos) leave it in fewer places, never in all of them.
    profiles = (tuple(p for p in _split_list(meta["profiles"]) if p in PROFILES)
                if meta.get("profiles") else None)
    return Agent(name=name, description=description, prompt=m.group(2).strip(),
                 tools=tools, model=meta.get("model", "").strip("'\"") or None,
                 profiles=profiles, source=source, path=str(path) if path else None)


def _load_dir(directory, source):
    found = []
    if not directory or not Path(directory).is_dir():
        return found
    for p in sorted(Path(directory).glob("*.md")):
        try:
            agent = parse_agent_file(p.read_text(), source, p)
        except OSError:
            continue
        if agent:
            found.append(agent)
    return found


def discover_agents(cwd, include_project=False):
    """Built-in agents, then your own (~/.config/superserve/agents), then the
    project's (.superserve/agents) when asked for; later ones win by name."""
    agents = {a.name: a for a in BUILTIN_AGENTS}
    for a in _load_dir(user_agents_dir(), "user"):
        agents[a.name] = a
    if include_project:
        for a in _load_dir(project_agents_dir(cwd), "project"):
            agents[a.name] = a
    return list(agents.values())


# ---------------------------------------------------------------------------
# Workflows
# ---------------------------------------------------------------------------

# Role -> agent per profile: accelerated uses the specialists, turbo the
# speed agents (as accelgen's turbo and mega profiles did).
ROLE_AGENTS = {
    "recon":     {"accelerated": "scout",     "turbo": "triage"},
    "plan":      {"accelerated": "architect", "turbo": "architect"},
    "implement": {"accelerated": "worker",    "turbo": "sprinter"},
    "review":    {"accelerated": "reviewer",  "turbo": "reviewer"},
    "debug":     {"accelerated": "debugger",  "turbo": "debugger"},
    "verify":    {"accelerated": "reviewer",  "turbo": "sprinter"},
}

WORKFLOWS = {
    "feature": {
        "description": "recon, plan, implement, then review a change",
        "input_required": True,
        "phases": [
            {"id": "recon", "title": "Recon", "steps": [
                {"role": "recon", "task": "Map the code this goal touches: {input}\n\nReport the entry points, the files and functions involved, and the existing patterns to follow."},
                {"role": "recon", "task": "Find the tests, build commands and conventions relevant to: {input}\n\nReport the exact commands that would verify a change."},
            ]},
            {"id": "plan", "title": "Plan", "steps": [
                {"role": "plan", "task": "Using this recon:\n\n{previous}\n\nWrite a numbered implementation plan for: {input}\nName exact files and a done-when check per step. Don't include review or verification steps."},
            ]},
            {"id": "implement", "title": "Implement", "steps": [
                {"role": "implement", "task": "Implement this plan end to end:\n\n{previous}\n\nGoal: {input}\n\nMake focused changes and run the relevant checks. Report the files changed and anything the reviewer must know."},
            ]},
            {"id": "review", "title": "Review", "steps": [
                {"role": "review", "task": "Review the implementation below against the goal: {input}\n\n{previous}\n\nReport concrete findings with file:line, a verdict, and the test result if you ran one."},
            ]},
        ],
    },
    "review": {
        "description": "review the current uncommitted change and verify it",
        "input_required": False,
        "phases": [
            {"id": "recon", "title": "Change recon", "steps": [
                {"role": "recon", "task": "Collect the current change: run git status and git diff (staged and unstaged). Summarize the intent, the files touched and the risky areas.\n\nExtra focus: {input}"},
            ]},
            {"id": "review", "title": "Review", "steps": [
                {"role": "review", "task": "Review this change:\n\n{previous}\n\nReport findings by severity with file:line, a verdict, and any test gaps."},
            ]},
            {"id": "verify", "title": "Verify", "optional": True, "steps": [
                {"role": "verify", "task": "Run the tests and build checks for the change below and report the exact commands and results. Don't fix anything.\n\n{previous}"},
            ]},
        ],
    },
    "debug": {
        "description": "reproduce a bug, fix the root cause, then verify",
        "input_required": True,
        "phases": [
            {"id": "repro", "title": "Reproduce", "steps": [
                {"role": "debug", "task": "Reproduce and isolate this failure:\n\n{input}\n\nReport a minimal reproduction, the exact failing command, and the suspected root cause with evidence."},
            ]},
            {"id": "fix", "title": "Fix", "steps": [
                {"role": "implement", "task": "Fix the root cause described below with the smallest change that works, then re-run the reproduction.\n\n{previous}"},
            ]},
            {"id": "verify", "title": "Verify", "steps": [
                {"role": "verify", "task": "Independently verify the fix below: re-run the reproduction and the nearest tests, and report exact commands and results.\n\n{previous}"},
            ]},
        ],
    },
}


def role_agent(step, profile_name):
    if step.get("agent"):
        return step["agent"]
    roles = ROLE_AGENTS.get(step.get("role", ""), {})
    return roles.get(profile_name) or roles.get("accelerated")


def expand_task(template, inp, previous, outputs):
    text = template.replace("{input}", inp or "(none)").replace("{previous}", previous)
    return re.sub(r"\{phase:([\w-]+)\}", lambda m: outputs.get(m.group(1), ""), text)


# ---------------------------------------------------------------------------
# The helper server and model swapping
# ---------------------------------------------------------------------------

# The pi proxy has 11435 and the main Ollama 11434.
HELPER_PORT = 11436


def helper_host():
    return f"http://127.0.0.1:{HELPER_PORT}"


def _state_path():
    from . import config
    return config.data_dir() / "helper_server.json"


def _get_json(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _post_json(url, body, timeout=60):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def server_up(host):
    try:
        _get_json(f"{host}/api/tags", timeout=2)
        return True
    except Exception:
        return False


def loaded_models(host):
    try:
        return [m.get("name") for m in _get_json(f"{host}/api/ps").get("models", [])]
    except Exception:
        return []


def unload(host, model):
    """Ask a server to drop a model from memory right away."""
    try:
        _post_json(f"{host}/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except Exception:
        pass


def _read_state():
    try:
        return json.loads(_state_path().read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _pid_is_ollama(pid):
    """Is that process Ollama? (/proc on Linux; ps where there's none, e.g. macOS)"""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip() == "ollama"
    except FileNotFoundError:
        if Path("/proc/self").exists():
            return False  # Linux: no such process
    except OSError:
        return False
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "comm="], capture_output=True,
                             text=True, timeout=5, stdin=subprocess.DEVNULL).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return os.path.basename(out) == "ollama"


def helper_status():
    """{'running': bool, 'parallel': n, 'context': n, 'pid': n} for status."""
    state = _read_state() or {}
    return {"running": server_up(helper_host()), **state}


def stop_helper_server():
    """Stop the helper server SuperServe started (only that one). True if stopped."""
    state = _read_state()
    stopped = False
    if state and _pid_is_ollama(state.get("pid", -1)):
        try:
            os.kill(state["pid"], signal.SIGTERM)
            for _ in range(80):
                if not _pid_is_ollama(state["pid"]):
                    break
                time.sleep(0.25)
            stopped = True
        except OSError:
            pass
    try:
        _state_path().unlink()
    except OSError:
        pass
    return stopped


def ensure_helper_server(prof):
    """Start the helper server with the profile's settings, or restart it if
    it runs with different ones. Returns its address."""
    from . import cli
    host = helper_host()
    want = {"parallel": prof["parallel"], "context": prof["context"]}
    state = _read_state()
    if state and state.get("port") != HELPER_PORT:
        # One started on an older port (before 11436): it'd hold on to memory.
        stop_helper_server()
        state = None
    if server_up(host):
        if not state:
            return host  # something else serves this port; use it as it is
        if all(state.get(k) == v for k, v in want.items()):
            return host
        stop_helper_server()
    if not cli.cmd_instance_has_ollama():
        raise RuntimeError("Ollama isn't installed, so helpers can't start. "
                           "Run `superserve setup`.")
    from . import config
    log = config.data_dir() / "helper_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ,
           "OLLAMA_HOST": f"127.0.0.1:{HELPER_PORT}",
           "OLLAMA_NUM_PARALLEL": str(prof["parallel"]),
           "OLLAMA_CONTEXT_LENGTH": str(prof["context"]),
           "OLLAMA_MAX_LOADED_MODELS": "1",
           "OLLAMA_KEEP_ALIVE": "2m"}
    with open(log, "ab") as fh:
        proc = subprocess.Popen([cli._ollama_bin(), "serve"], stdout=fh, stderr=fh,
                                stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    _state_path().write_text(json.dumps({"pid": proc.pid, "port": HELPER_PORT, **want}))
    for _ in range(120):
        if server_up(host):
            return host
        if proc.poll() is not None:
            break
        time.sleep(0.25)
    raise RuntimeError(f"The helper server didn't start (see {log}).")


class Helpers:
    """Context manager: frees the GPU for the helpers, then hands it back.

    On entry the main server's models are unloaded and the helper server is
    started; on exit the helper models are unloaded, so the main model loads
    again with the whole GPU on its next reply."""

    def __init__(self, prof, main_host, models, report=None, swap=True):
        self.prof, self.main_host, self.models = prof, main_host, models
        self.report = report or (lambda *a, **k: None)
        self.swap = swap
        self.host = None

    def __enter__(self):
        from . import providers
        if self.models and all(providers.is_cloud(m) for m in self.models):
            # Cloud helpers: nothing to load, the GPU stays with the main model.
            self.swap = False
            self.host = self.main_host
            self.report("swap", text=f"helpers on {', '.join(self.models)} (cloud)")
            return self
        if self.swap:
            for m in loaded_models(self.main_host):
                self.report("swap", text=f"unloading {m} to make room for the helpers")
                unload(self.main_host, m)
        self.report("swap", text=f"starting helpers on {', '.join(self.models)}")
        self.host = ensure_helper_server(self.prof)
        return self

    def __exit__(self, *exc):
        if self.swap and self.host:
            for m in loaded_models(self.host):
                unload(self.host, m)
        return False


# ---------------------------------------------------------------------------
# Running helpers
# ---------------------------------------------------------------------------

@dataclass
class Result:
    index: int
    agent: str
    task: str
    ok: bool = False
    output: str = ""
    seconds: float = 0.0
    tokens: int = 0
    steps: int = 0
    changes: int = 0      # successful write/edit/bash calls
    errors: int = 0       # write/edit/bash calls that failed
    files: list = field(default_factory=list)  # paths it wrote or edited
    problems: list = field(default_factory=list)  # left over after checking
    aborted: bool = False


def files_in_task(task, cwd, budget):
    """Current contents of the project files a task names, to put in front
    of the helper so it starts from the real code (the 7B otherwise often
    edits text it imagined). Stays within `budget` characters."""
    found = []
    for m in re.finditer(r"[\w./~-]+\.[A-Za-z0-9]{1,8}\b", task):
        name = m.group(0).rstrip(".")
        path = _norm(os.path.join(cwd, name))
        if name in [f for f, _ in found] or not os.path.isfile(path):
            continue
        try:
            if os.path.getsize(path) > budget:
                continue
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            continue
        if sum(len(t) for _, t in found) + len(text) > budget:
            continue  # too big for what's left; a smaller file may still fit
        found.append((name, text))
    return found


def task_message(task, files):
    if not files:
        return f"Task: {task}"
    parts = [f"Task: {task}", "", "Current contents of the files it names (line numbers "
             "are for reference only, they're not part of the file):"]
    for name, text in files:
        numbered = "\n".join(f"{i + 1:4}| {l}" for i, l in enumerate(text.split("\n")))
        parts.append(f"\n{name}:\n{numbered}")
    parts.append("\nUse these exact contents for edit's old_text.")
    return "\n".join(parts)


def subagent_system(agent, cwd):
    home = os.path.expanduser("~")
    return (
        "You are a SuperServe helper agent: a local coding assistant with tools to run "
        "shell commands and read and change files, doing one part of a larger job. "
        f"The user's home directory is \"{home}\" and the working directory is "
        f"\"{cwd}\". A file name that doesn't start with / or ~ is relative to the "
        "working directory. Do the task by calling your tools: read a file before you "
        "edit it, and use edit to change part of a file. Never say you changed, ran or "
        "found something you didn't do with a tool. The user may decline a command or "
        "file change; if so, don't retry it. When you're done, reply with a short "
        "summary of what you did and anything the coordinator should know.\n\n"
        + agent.prompt)


KEEP_GOING = ("Don't ask: you have what you need, and no one can answer you. Continue "
              "until the whole task is done, using the tools, then report what they did.")


def _asks_for_input(reply):
    """A reply that stops to ask for something instead of finishing."""
    tail = reply.strip()[-300:].lower()
    return tail.endswith("?") or any(p in tail for p in (
        "please provide", "could you provide", "can you provide", "let me know",
        "please share", "please confirm", "would you like"))


def _missing_created_files(task, cwd, existed):
    """Files the task names that didn't exist at the start and still don't."""
    if not re.search(r"\b(create|write|add|make|new)\b", task, re.I):
        return []
    missing = []
    for m in re.finditer(r"[\w./~-]+\.[A-Za-z0-9]{1,8}\b", task):
        name = m.group(0).rstrip(".")
        path = _norm(os.path.join(cwd, name))
        if path not in existed and not os.path.exists(path) and name not in missing:
            missing.append(name)
    return [f"{n} still doesn't exist; the task asks for it to be created" for n in missing]


NUDGE = ("You haven't changed any file yet. If the task asks for a change, make it now "
         "by calling the tools (edit for part of a file, write for a new file), then "
         "report what they did. If the task needs no change, just repeat your answer.")


HELPER_MAX_TOKENS = 2048     # per reply: stops a helper stuck repeating itself
HELPER_TIME_LIMIT = 180      # seconds of work per helper (approval waits don't count)


class _HelperOut:
    """Renderer for one helper: nothing is shown as it writes; tool use and
    token counts are reported to the coordinator."""

    def __init__(self, result, report):
        self.result, self.report = result, report
        self.read_paths = set()
        self.pending = None

    def text(self, frag): pass
    def wait(self, label="thinking"): pass
    def line(self, *a, **k): pass
    def flush(self): pass
    def end(self): pass
    def declined(self): pass

    def tool_call(self, name, args):
        self.result.steps += 1
        self.pending = (name, str(args.get("path") or ""))
        if name == "read" and args.get("path"):
            self.read_paths.add(_norm(args["path"]))
        self.report("tool", index=self.result.index, agent=self.result.agent,
                    name=name, args=args)

    def tool_result(self, name, ok, output):
        pname, path = self.pending or (name, "")
        self.pending = None
        if name not in ("write", "edit", "bash"):
            return
        failed = not ok or str(output).startswith(("Error", "Refused", "Not applied"))
        if failed:
            self.result.errors += 1
            return
        self.result.changes += 1
        if name in ("write", "edit") and path:
            self.read_paths.add(_norm(path))  # it knows what it just wrote
            if path not in self.result.files:
                self.result.files.append(path)

    def stats(self, stats):
        self.result.tokens = stats.get("completion_tokens") or self.result.tokens


def _norm(path):
    return os.path.abspath(os.path.expanduser(str(path)))


def _guard_for(out):
    """Refuse a helper's write over an existing file it hasn't read: the 7B
    sometimes 'rewrites' a file from imagination."""
    def guard(name, args):
        if name == "write" and args.get("path"):
            p = _norm(args["path"])
            if os.path.isfile(p) and p not in out.read_paths:
                return (f"Refused: {args['path']} already exists and you haven't read it. "
                        "Read it first, then use edit to change part of it.")
        return None
    return guard


def _top_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names.add((a.asname or a.name).split(".")[0])
    return names


_BUILTINS = set(dir(__import__("builtins"))) | {"__file__", "__name__", "__doc__"}


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _own_nodes(scope):
    """The nodes of a module, function or class body that belong to it, not
    to the functions and classes inside it (those are yielded themselves,
    without what's in them)."""
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        stack = list(scope.body) + [scope.args]
    else:
        stack = list(scope.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def _bound(scope):
    """Names bound in a scope itself: parameters, assignments, imports,
    nested def / class names, except / with / match targets."""
    names = set()
    for node in _own_nodes(scope):
        if isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, _SCOPES):
            names.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
    return names


def _undefined_names(tree, rel):
    """Names a function uses that nothing defines (its own names, those of
    the functions around it, module names, builtins): usually a
    half-finished change."""
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
           for n in ast.walk(tree)):
        return []  # "from x import *": what it brings in can't be told
    module_names = _bound(tree)
    for node in ast.walk(tree):  # global / nonlocal anywhere name module-level things
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            module_names.update(node.names)
    problems = []

    def visit(scope, outer):
        """Check the functions in `scope`; `outer` holds the names of the
        functions around them (a class body's names aren't seen inside its
        methods, so classes pass theirs on unchanged)."""
        for node in _own_nodes(scope):
            if isinstance(node, ast.ClassDef):
                visit(node, outer)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                seen = outer | _bound(node)
                missing = {}
                for n in _own_nodes(node):
                    if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                            and n.id not in seen and n.id not in module_names
                            and n.id not in _BUILTINS):
                        missing.setdefault(n.id, n.lineno)
                for name, line in sorted(missing.items(), key=lambda x: x[1]):
                    problems.append(f"{rel} line {line}: {node.name} uses {name}, which "
                                    "isn't defined (missing parameter or import?)")
                visit(node, seen)
    visit(tree, set())
    return problems


def check_python(paths, cwd):
    """Problems a helper's change left in Python files, found without running
    anything: syntax errors, a function defined twice, a docstring placed
    above a def, and imports between local modules that no longer resolve."""
    problems = []
    changed = [p for p in (_norm(os.path.join(cwd, x)) for x in paths)
               if p.endswith(".py") and os.path.isfile(p)]
    if not changed:
        return problems
    trees = {}
    for path in changed:
        rel = os.path.relpath(path, cwd)
        try:
            src = open(path, encoding="utf-8").read()
            tree = ast.parse(src)
        except SyntaxError as e:
            problems.append(f"{rel} line {e.lineno}: syntax error: {e.msg}")
            continue
        except (OSError, UnicodeDecodeError):
            continue
        trees[path] = tree
        problems.extend(_undefined_names(tree, rel))
        for body in [tree.body] + [n.body for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            seen = {}
            for i, node in enumerate(body):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name in seen:
                        problems.append(f"{rel} line {node.lineno}: {node.name} is defined "
                                        f"twice (also line {seen[node.name]}); remove one")
                    seen[node.name] = node.lineno
                    prev = body[i - 1] if i else None
                    if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and isinstance(prev, ast.Expr)
                            and isinstance(getattr(prev, "value", None), ast.Constant)
                            and isinstance(prev.value.value, str)
                            and not ast.get_docstring(node)):
                        problems.append(
                            f"{rel} line {prev.lineno}: the string above def {node.name} "
                            "isn't a docstring; a docstring must be the first line inside "
                            "the function, indented under the def")
    # Imports between modules in the working folder.
    local = {}
    for name in os.listdir(cwd):
        if name.endswith(".py"):
            local[name[:-3]] = _norm(os.path.join(cwd, name))
    changed_mods = {m for m, p in local.items() if p in changed}
    for mod, path in local.items():
        try:
            tree = trees.get(path) or ast.parse(open(path, encoding="utf-8").read())
        except (SyntaxError, OSError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ImportFrom) and node.level == 0
                    and node.module in local):
                continue
            if path not in changed and node.module not in changed_mods:
                continue
            try:
                target = trees.get(local[node.module]) or ast.parse(
                    open(local[node.module], encoding="utf-8").read())
            except (SyntaxError, OSError, UnicodeDecodeError):
                continue
            defined = _top_names(target)
            for a in node.names:
                if a.name != "*" and a.name not in defined:
                    problems.append(f"{mod}.py line {node.lineno}: imports {a.name} from "
                                    f"{node.module}, which doesn't define it any more")
    return problems


def _code_block(text):
    """The largest fenced code block in a reply, or None."""
    blocks = re.findall(r"```[\w+-]*[ \t]*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else None


class Run:
    """One accelgen call: the helpers it starts share approvals, stopping and
    progress reporting."""

    def __init__(self, session, out=None, cancel=None, host=None):
        from . import chat
        self.chat = chat
        self.session = session
        self.out = out
        self.cancel = cancel
        self.host = host
        self.profile_name = session.profile
        self.prof = profile(session.profile)
        self.model = helper_model()
        self.approval_lock = threading.Lock()
        self.children = set()
        self.children_lock = threading.Lock()
        self.counter = 0
        self.counter_lock = threading.Lock()
        self.waited = {}
        self.time_limit = HELPER_TIME_LIMIT

    # -- reporting -------------------------------------------------------------
    def report(self, kind, **data):
        fn = getattr(self.out, "subagent", None)
        if fn:
            try:
                fn(kind, data)
            except Exception:
                pass

    # -- approvals ---------------------------------------------------------------
    def _confirm(self, label):
        from . import tools
        base = self.session.confirm

        def confirm(name, args):
            if name not in tools.ASK_FIRST or getattr(base, "state", {}).get("allow_all"):
                return base(name, args)
            waited_from = time.monotonic()
            try:
                with self.approval_lock:  # one question at a time
                    if self.cancel is not None and self.cancel.is_set():
                        return False
                    self.report("approval", label=label)
                    if self.out is not None and hasattr(self.out, "flush"):
                        self.out.flush()
                    self.chat.set_requester(label)
                    try:
                        return base(name, args)
                    finally:
                        self.chat.set_requester(None)
            finally:  # waiting for the user doesn't count against the time limit
                self.waited[label] = self.waited.get(label, 0) + time.monotonic() - waited_from
        if hasattr(base, "state"):
            confirm.state = base.state
        return confirm

    # -- stopping ----------------------------------------------------------------
    def _watch_cancel(self, done):
        while not done.wait(0.1):
            if self.cancel is not None and self.cancel.is_set():
                with self.children_lock:
                    for c in list(self.children):
                        c.trigger()
                return

    def _check(self):
        if self.cancel is not None and self.cancel.is_set():
            raise KeyboardInterrupt

    # -- one helper --------------------------------------------------------------
    def run_one(self, agent, task):
        with self.counter_lock:
            self.counter += 1
            index = self.counter
        result = Result(index=index, agent=agent.name, task=task)
        label = f"helper {index} ({agent.name})"
        self.report("start", index=index, agent=agent.name, task=task)
        started = time.monotonic()
        child = self.chat.Cancel()
        with self.children_lock:
            self.children.add(child)
        preloaded = files_in_task(task, self.session.cwd, budget=self.prof["context"] * 3 // 2)
        existed = {_norm(os.path.join(self.session.cwd, m.group(0).rstrip(".")))
                   for m in re.finditer(r"[\w./~-]+\.[A-Za-z0-9]{1,8}\b", task)
                   if os.path.exists(os.path.join(self.session.cwd, m.group(0).rstrip(".")))}
        history = [{"role": "system", "content": subagent_system(agent, self.session.cwd)},
                   {"role": "user", "content": task_message(task, preloaded)}]
        timed_out = threading.Event()
        finished = threading.Event()

        def watchdog():
            while not finished.wait(0.5):
                busy = time.monotonic() - started - self.waited.get(label, 0)
                if busy > self.time_limit:
                    timed_out.set()
                    child.trigger()
                    return
        threading.Thread(target=watchdog, daemon=True).start()
        try:
            if self.cancel is not None and self.cancel.is_set():
                raise KeyboardInterrupt
            hout = _HelperOut(result, self.report)
            hout.read_paths.update(_norm(os.path.join(self.session.cwd, n)) for n, _ in preloaded)
            turn = dict(confirm=self._confirm(label), out=hout, cancel=child,
                        allowed_tools=agent.tool_names(), guard=_guard_for(hout),
                        max_tokens=HELPER_MAX_TOKENS, seen_paths=hout.read_paths)
            model = agent.model or self.model
            can_change = bool({"write", "edit"} & set(agent.tool_names()))
            reply = self.chat.agent_turn(self.host, model, history, **turn)
            if reply is not None and result.changes == 0 and can_change:
                # Small models sometimes describe the work instead of doing it.
                history.append({"role": "user", "content": NUDGE})
                reply = self.chat.agent_turn(self.host, model, history, **turn)
            elif reply is not None and can_change and _asks_for_input(reply):
                # ...or stop halfway to ask for something they already have.
                history.append({"role": "user", "content": KEEP_GOING})
                reply = self.chat.agent_turn(self.host, model, history, **turn)

            def find_problems():
                found = check_python(result.files, self.session.cwd)
                if can_change:
                    found += _missing_created_files(task, self.session.cwd, existed)
                return found
            problems = find_problems()
            for _ in range(2):  # two chances to fix what the checks found
                if not problems or reply is None:
                    break
                self.report("check", index=index, agent=agent.name, problems=problems)
                history.append({"role": "user", "content": (
                    "Checking your changes found problems:\n- " + "\n- ".join(problems)
                    + "\nFix them now with your tools (read the file again first), then "
                    "reply with a short summary.")})
                reply = self.chat.agent_turn(self.host, model, history, **turn)
                problems = find_problems()
            # Still not right: fall back to asking for whole files (small ones only).
            budget = self.prof["context"] * 3 // 2
            targets = []
            if can_change and reply is not None:
                if problems:
                    for pr in problems:
                        fname = pr.split(" ", 1)[0]
                        if fname not in targets:
                            targets.append(fname)
                elif result.changes == 0:
                    targets = [n for n, _ in preloaded]
                    targets += [m.split(" ", 1)[0]
                                for m in _missing_created_files(task, self.session.cwd, existed)]
            for fname in targets[:2]:
                fpath = _norm(os.path.join(self.session.cwd, fname))
                if os.path.isfile(fpath) and os.path.getsize(fpath) > budget:
                    continue
                if os.path.isfile(fpath):
                    hout.read_paths.add(fpath)
                    current = open(fpath, encoding="utf-8", errors="replace").read()
                    reason = (f"Your changes to {fname} aren't right yet" +
                              (": " + "; ".join(p for p in problems if p.startswith(fname))
                               if problems else ".") +
                              f"\nIts current contents:\n```\n{current}```")
                else:
                    reason = f"{fname} still needs to be created."
                self.report("check", index=index, agent=agent.name,
                            problems=[f"asking for the whole of {fname}"])
                self.whole_file(model, history, fname, reason, turn["confirm"], child, hout)
                problems = find_problems()
            if targets and not problems:
                reply = (reply or "") + "\n\n(Then wrote the complete file after its edits " \
                    "didn't work out; the checks now pass.)"
            result.problems = problems
            if reply is None:
                last = next((m.get("content") for m in reversed(history)
                             if m.get("role") == "assistant" and m.get("content")), "")
                result.output = (last + "\n\n" if last else "") + \
                    f"(stopped after {self.chat.MAX_AGENT_TURNS} tool steps)"
                result.ok = bool(last)
            else:
                result.output = reply.strip() or "(no output)"
                result.ok = True
            if problems:
                result.ok = False
                result.output += ("\n\nProblems still in its changes:\n- "
                                  + "\n- ".join(problems))
            elif can_change and result.errors and not result.changes:
                result.ok = False
                result.output += f"\n\n(none of its {result.errors} edits worked)"
        except KeyboardInterrupt:
            if timed_out.is_set() and not (self.cancel is not None and self.cancel.is_set()):
                result.output = (f"(stopped: still going after {self.time_limit // 60} "
                                 "minutes, probably stuck)")
            else:
                result.aborted = True
                result.output = "(stopped)"
        except Exception as e:  # a failed helper is data, not a crash
            result.output = f"failed: {e}"
        finally:
            finished.set()
            with self.children_lock:
                self.children.discard(child)
        result.seconds = time.monotonic() - started
        self.report("done", index=index, agent=agent.name, ok=result.ok,
                    seconds=result.seconds, tokens=result.tokens, aborted=result.aborted)
        return result

    def whole_file(self, model, history, name, reason, confirm, child, hout):
        """Fallback when tool edits don't work out: ask for the complete file in a
        code block (small models do this far better than exact edit calls),
        check it, then write it like any other change, with approval."""
        from . import tools
        path = _norm(os.path.join(self.session.cwd, name))
        prompt = (f"{reason}\nReply with only the complete contents {name} should have, "
                  "in a single code block: the whole file, with every change the task "
                  "needs and nothing else changed.")
        history.append({"role": "user", "content": prompt})
        resp = self.chat._stream_chat(
            f"{self.host}/v1/chat/completions",
            self.chat._make_request(model, history, False, max_tokens=HELPER_MAX_TOKENS),
            cancel=child)
        if resp.get("_looped"):
            return False  # it got stuck repeating itself: not a whole file
        reply = resp["choices"][0]["message"].get("content") or ""
        history.append({"role": "assistant", "content": reply})
        content = _code_block(reply)
        if not content or not content.strip():
            return False
        if not content.endswith("\n"):
            content += "\n"
        if name.endswith(".py"):
            try:
                ast.parse(content)
            except SyntaxError:
                return False
        try:
            if os.path.isfile(path) and open(path, encoding="utf-8").read() == content:
                return False  # nothing to change: don't ask for an approval
        except (OSError, UnicodeDecodeError):
            pass
        args = {"path": path, "content": content}
        hout.tool_call("write", args)
        if not confirm("write", args):
            hout.tool_result("write", False, "Refused: declined")
            return False
        ok, output = tools.run_tool("write", args)
        hout.tool_result("write", ok, output)
        return ok and not output.startswith("Error")

    def run_parallel(self, jobs, concurrency=None):
        """jobs: [(Agent, task)] -> [Result] in the same order."""
        limit = max(1, min(concurrency or self.prof["parallel"], self.prof["parallel"], len(jobs)))
        with ThreadPoolExecutor(limit) as pool:
            return list(pool.map(lambda job: self.run_one(*job), jobs))

    # -- goal splitting ------------------------------------------------------------
    def split_goal(self, goal):
        self.report("phase", title="Splitting the goal into parallel tasks")
        child = self.chat.Cancel()
        with self.children_lock:
            self.children.add(child)
        try:
            resp = self.chat._stream_chat(
                f"{self.host}/v1/chat/completions",
                self.chat._make_request(self.model, [
                    {"role": "system", "content": SPLITTER.prompt},
                    {"role": "user", "content": goal}], False),
                cancel=child)
            text = resp["choices"][0]["message"].get("content") or ""
        except KeyboardInterrupt:
            raise
        except Exception:
            return []
        finally:
            with self.children_lock:
                self.children.discard(child)
        return parse_plan(text)


def parse_plan(text, limit=6):
    """Pull a JSON list of task strings out of a reply, tolerating prose and fences."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    tasks = []
    for item in items:
        if isinstance(item, dict):
            item = item.get("task") or item.get("description") or ""
        if isinstance(item, str) and item.strip():
            tasks.append(item.strip())
    return tasks[:limit]


# ---------------------------------------------------------------------------
# The accelgen tool
# ---------------------------------------------------------------------------

TOOL_NAME = "accelgen"
MODES = ("task", "tasks", "goal", "chain", "workflow")
OUTPUT_BUDGET = 12000  # characters of helper output sent back to the main model


def tool_definition(profile_name, agents):
    prof = profile(profile_name)
    offered = [a for a in agents if a.available_in(profile_name)]
    agent_list = "; ".join(f"{a.name}: {a.description}" for a in offered)
    flows = "; ".join(f"{n}: {w['description']}" for n, w in WORKFLOWS.items())
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Hand work to helper agents that run on a fast model, "
                f"{prof['parallel']} at a time, each in its own fresh context. Use it for "
                "work that splits into independent parts (several files, modules or "
                "questions), for exploring a codebase before a change, or to review a "
                "change. Helpers can read, run commands and edit files; the user still "
                "approves commands and file changes. Give each task everything it needs: "
                "helpers don't see this conversation. Don't use it for a quick question "
                "or a one-line change you can just do. Use exactly one of: task (one "
                "helper), tasks (several in parallel), goal (split automatically into "
                "parallel tasks), chain (in order; '{previous}' in a task is replaced by "
                f"the previous result), workflow. Agents: {agent_list}. "
                f"Workflows: {flows}."),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "one task for one helper"},
                    "tasks": {"type": "array", "description": "independent tasks run in parallel",
                              "items": {"type": "object", "properties": {
                                  "task": {"type": "string"},
                                  "agent": {"type": "string"}}, "required": ["task"]}},
                    "goal": {"type": "string",
                             "description": "a goal to split into parallel tasks automatically"},
                    "chain": {"type": "array", "description": "tasks run one after another",
                              "items": {"type": "object", "properties": {
                                  "task": {"type": "string"},
                                  "agent": {"type": "string"}}, "required": ["task"]}},
                    "workflow": {"type": "object", "properties": {
                        "name": {"type": "string", "enum": list(WORKFLOWS)},
                        "input": {"type": "string",
                                  "description": "the goal, change focus or bug"}},
                        "required": ["name"]},
                    "agent": {"type": "string",
                              "description": f"helper to use (default {prof['default_agent']})"},
                },
            },
        },
    }


def _as_jobs(items):
    """Accept [{"task": ..., "agent": ...}], ["task", ...] or a single dict/str."""
    if isinstance(items, (str, dict)):
        items = [items]
    jobs = []
    for item in items or []:
        if isinstance(item, str) and item.strip():
            jobs.append({"task": item.strip()})
        elif isinstance(item, dict):
            task = item.get("task") or item.get("description") or item.get("prompt")
            if isinstance(task, str) and task.strip():
                jobs.append({"task": task.strip(), "agent": item.get("agent")})
    return jobs


def _short(text, n=70):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _cap(text, n):
    text = text.strip()
    return text if len(text) <= n else text[:n].rstrip() + f"\n… ({len(text) - n} more characters cut)"


def format_results(results, seconds, model, parallel, heading=None):
    n_ok = sum(r.ok for r in results)
    lines = [heading or f"Helpers finished {n_ok} of {len(results)} task(s) in {seconds:.0f}s "
                        f"({model}, up to {parallel} at a time)."]
    per = max(1500, OUTPUT_BUDGET // max(len(results), 1))
    for r in results:
        status = "ok" if r.ok else ("stopped" if r.aborted else "failed")
        lines.append(f"\n### {r.index}. {r.agent}: {_short(r.task)}  [{status}, {r.seconds:.0f}s]")
        if r.files:
            lines.append("Files it changed: " + ", ".join(r.files))
        lines.append(_cap(r.output, per))
    changed = sorted({f for r in results for f in r.files})
    if changed:
        lines.append("\nHelpers run on a small model and can get edits wrong. Read "
                     + ", ".join(changed) + " to check the changes before telling the user "
                     "the work is done, and fix anything that's wrong.")
    return "\n".join(lines)


def run_tool(args, session, out=None, cancel=None):
    """Run an accelgen call. Returns (ok, output for the model)."""
    prof = profile(session.profile)
    if not is_active(session.profile):
        return False, ("Error: helpers are off (profile 'regular'). Do the work yourself, "
                       "or ask the user to turn them on with /accel.")
    if not isinstance(args, dict):
        return False, "Error: accelgen needs an object with one of: " + ", ".join(MODES)
    given = [m for m in MODES if args.get(m)]
    if len(given) != 1:
        return False, ("Error: give exactly one of task, tasks, goal, chain or workflow "
                       f"(got {', '.join(given) or 'none'}).")
    mode = given[0]

    agents = {a.name: a for a in discover_agents(session.cwd,
                                                 include_project=session.project_agents)}
    default_name = args.get("agent") or prof["default_agent"]

    picked = []  # every agent that will run: their models are the helpers' models

    def pick(name):
        name = (name or default_name or "worker").strip()
        agent = agents.get(name)
        if agent is None:
            raise ValueError(f"unknown agent {name!r}; available: {', '.join(sorted(agents))}")
        if not agent.available_in(session.profile):
            raise ValueError(f"agent {name!r} isn't available in the {session.profile} profile")
        picked.append(agent)
        return agent

    try:
        if mode == "task":
            plan = [(pick(None), str(args["task"]))]
        elif mode in ("tasks", "chain"):
            jobs = _as_jobs(args[mode])
            if not jobs:
                raise ValueError(f"{mode} needs at least one task")
            plan = [(pick(j.get("agent")), j["task"]) for j in jobs[:8]]
        elif mode == "goal":
            plan = None
            pick(None)  # the goal's parts go to the default agent
        else:
            plan = None
            wf = args["workflow"]
            if isinstance(wf, str):
                wf = {"name": wf}
            name = str(wf.get("name", "")).strip().lower()
            if name not in WORKFLOWS:
                raise ValueError(f"unknown workflow {name!r}; available: {', '.join(WORKFLOWS)}")
            if WORKFLOWS[name]["input_required"] and not str(wf.get("input", "")).strip():
                raise ValueError(f"workflow {name!r} needs an input")
            for phase in WORKFLOWS[name]["phases"]:
                for step in phase["steps"]:
                    pick(role_agent(step, session.profile))
    except (ValueError, KeyError, TypeError) as e:
        return False, f"Error: {e}"

    run = Run(session, out, cancel)
    names = {run.model} | {a.model for a in picked if a.model}
    started = time.monotonic()
    done = threading.Event()
    watcher = threading.Thread(target=run._watch_cancel, args=(done,), daemon=True)
    watcher.start()
    try:
        with Helpers(prof, session.host, sorted(names), report=run.report) as helpers:
            run.host = helpers.host
            if mode == "goal":
                goal = str(args["goal"])
                tasks = run.split_goal(goal)
                run._check()
                if not tasks:
                    tasks = [goal]
                plan = [(pick(None), t) for t in tasks]
                results = run.run_parallel(plan)
            elif mode in ("task", "tasks"):
                results = run.run_parallel(plan)
            elif mode == "chain":
                results, previous = [], ""
                for i, (agent, task) in enumerate(plan):
                    run._check()
                    task = task.replace("{previous}", _cap(previous, prof["context"] * 3 // 4))
                    r = run.run_one(agent, task)
                    results.append(r)
                    if not r.ok:
                        break
                    previous = r.output
            else:
                return _run_workflow(run, args["workflow"], started)
        run._check()
    except KeyboardInterrupt:
        raise
    except RuntimeError as e:
        return False, f"Error: {e}"
    finally:
        done.set()
    seconds = time.monotonic() - started
    output = format_results(results, seconds, run.model, prof["parallel"])
    return any(r.ok for r in results), output


def _run_workflow(run, wf, started):
    if isinstance(wf, str):
        wf = {"name": wf}
    name = str(wf.get("name")).strip().lower()
    inp = str(wf.get("input", "") or "").strip()
    flow = WORKFLOWS[name]
    agents = {a.name: a for a in discover_agents(run.session.cwd,
                                                 include_project=run.session.project_agents)}
    handoff = run.prof["context"] * 3 // 4  # characters passed between phases
    outputs, previous, all_results, summary = {}, "", [], []
    ok = True
    for phase in flow["phases"]:
        run._check()
        run.report("phase", title=f"{phase['title']} ({name} workflow)")
        jobs = [(agents[role_agent(step, run.profile_name)],
                 expand_task(step["task"], inp, _cap(previous, handoff), outputs))
                for step in phase["steps"]]
        results = run.run_parallel(jobs)
        all_results.extend(results)
        combined = "\n\n".join(r.output for r in results)
        outputs[phase["id"]] = combined
        failed = [r for r in results if not r.ok]
        summary.append(f"{phase['title']}: {'ok' if not failed else 'failed'}")
        if failed and not phase.get("optional"):
            ok = False
            break
        previous = combined
    run._check()
    seconds = time.monotonic() - started
    heading = (f"Workflow '{name}' {'finished' if ok else 'stopped early'} in {seconds:.0f}s "
               f"({' → '.join(summary)}; {run.model}, up to {run.prof['parallel']} at a time).")
    return ok, format_results(all_results, seconds, run.model, run.prof["parallel"], heading)


# ---------------------------------------------------------------------------
# Text for /accel
# ---------------------------------------------------------------------------

def status_lines(profile_name, cwd, include_project=False):
    """Plain lines describing the profile, helpers and agents (for /accel)."""
    prof = profile(profile_name)
    lines = [f"profile: {profile_name} ({prof['description']})"]
    if is_active(profile_name):
        lines.append(f"helpers: {helper_model()}, {prof['parallel']} at a time, "
                     f"{prof['context']:,} tokens of context each")
    agents = discover_agents(cwd, include_project)
    for a in agents:
        mark = "" if a.available_in(profile_name) or not is_active(profile_name) else " (not in this profile)"
        src = "" if a.source == "built-in" else f" [{a.source}]"
        lines.append(f"  {a.name}{src}: {a.description}{mark}")
    return lines


def workflow_lines(profile_name):
    name = profile_name if is_active(profile_name) else "accelerated"
    lines = []
    for wname, wf in WORKFLOWS.items():
        phases = " → ".join(
            f"{p['id']}({'+'.join(role_agent(s, name) for s in p['steps'])})" for p in wf["phases"])
        lines.append(f"  {wname}: {wf['description']}")
        lines.append(f"      {phases}")
    return lines
