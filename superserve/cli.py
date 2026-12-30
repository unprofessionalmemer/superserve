"""Command-line entry point for SuperServe.

`superserve` on its own opens a chat. Everything else is a subcommand; run
`superserve -h` for the overview.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__, config, providers

DEFAULT_MODEL = config.DEFAULT_MODEL
OLLAMA_ENDPOINT = "http://localhost:11434"
OLLAMA_COMPAT_ENDPOINT = "http://localhost:11434/v1"

BANNER = """
     ▄▄▄▄▄▄▄    ▄▄▄▄▄▄▄    ▄▄        ┌──────────────────────────────────┐
    █▄    ▄█   ██▄   ▄██  ██         │  SuperServe — local, zero-cost  │
     ▄█▀▀█▄    ██▀▀▀██  ██          │  AI coding assistant           │
    █▄    ▄█   ██    ██  ██          └──────────────────────────────────┘
     ▀▀▀▀▀▀▀    ▀▀    ▀▀  ▀▀             runs 100% on this computer
""".strip("\n")

# SuperServe proxy: rewrites Ollama's inline tool calls into OpenAI format so
# pi can execute tools. pi points here instead of straight at Ollama.
PROXY_ENDPOINT = "http://localhost:11435"
PROXY_COMPAT_ENDPOINT = "http://localhost:11435/v1"

# Where SuperServe writes its pi integration config.
AGENT_DIR = Path(os.environ.get("PI_CODING_AGENT_DIR", "~/.pi/agent")).expanduser()

# User-local installation directory for Ollama (set up when no sudo is available).
# A source checkout keeps it in the project folder (where install.sh puts it);
# an npm or pip install keeps it with SuperServe's other data.
SOURCE_ROOT = Path(__file__).resolve().parent.parent
_CHECKOUT_OLLAMA = SOURCE_ROOT / ".ollama"
LOCAL_OLlama_DIR = (_CHECKOUT_OLLAMA if (SOURCE_ROOT / "install.sh").is_file()
                    or _CHECKOUT_OLLAMA.is_dir() else config.data_dir() / "ollama")


def _ui():
    """The rich UI module, with a clear message if its packages are missing."""
    try:
        from . import ui
        return ui
    except ImportError as e:
        sys.stderr.write(
            f"SuperServe's terminal UI needs the 'rich' and 'prompt_toolkit' packages ({e}).\n"
            "Install them with:  pip install rich prompt_toolkit textual\n")
        raise SystemExit(1)


def _which(cmd):
    return shutil.which(cmd)


# Where Ollama's program is when it isn't on PATH (e.g. SuperServe started
# from somewhere that didn't load the shell's profile): Homebrew on Apple
# silicon and Intel Macs, and inside the macOS app.
OLLAMA_ELSEWHERE = ("/opt/homebrew/bin/ollama", "/usr/local/bin/ollama",
                    "/Applications/Ollama.app/Contents/Resources/ollama",
                    "~/Applications/Ollama.app/Contents/Resources/ollama")


def _ollama_bin():
    """Return the path to the ollama binary, preferring the user-local copy."""
    local = LOCAL_OLlama_DIR / "bin" / "ollama"
    if local.is_file():
        return str(local)
    found = _which("ollama")
    if found:
        return found
    for path in OLLAMA_ELSEWHERE:
        path = os.path.expanduser(path)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return "ollama"


def _run(args, capture=False, check=True):
    # Substitute a properly-resolved ollama path if the first arg is 'ollama'.
    if args and args[0] == "ollama":
        args = [_ollama_bin()] + args[1:]
    env = {**os.environ, "OLLAMA_HOST": OLLAMA_ENDPOINT}
    try:
        if capture:
            return subprocess.run(args, capture_output=True, text=True, env=env)
        return subprocess.run(args, check=check, env=env)
    except FileNotFoundError:
        print(f"  [ERROR] '{args[0]}' not found. Is the backend installed?")
        print("          Run `superserve setup` first.")
        raise SystemExit(1)


def _model(args):
    """The model to use: -m if given, else the configured default."""
    return getattr(args, "model", None) or config.get("model")


# ---------------------------------------------------------------------------
# Server state
# ---------------------------------------------------------------------------

def cmd_instance_has_ollama():
    """True if an usable ollama binary exists (PATH or user-local)."""
    return (_ollama_bin() != "ollama") or _which("ollama") is not None


def is_ollama_running(silent=False):
    """Determine whether the local Ollama server is up by asking it directly."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_ENDPOINT}/api/tags", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_proxy_running():
    """Return True if the SuperServe proxy is listening on PROXY_ENDPOINT,
    whether or not Ollama behind it is up."""
    try:
        with urllib.request.urlopen(f"{PROXY_ENDPOINT}/superserve/health", timeout=3) as r:
            return r.status == 200
    except urllib.error.HTTPError:
        return True  # it answered: an older proxy passes the check on to Ollama
    except Exception:
        return False


def _api(path, payload=None, timeout=10):
    """GET (or POST payload to) the Ollama API; returns parsed JSON or None."""
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"{OLLAMA_ENDPOINT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def list_models():
    """Return the list of installed model tags, or empty on failure."""
    data = _api("/api/tags") or {}
    return sorted(m.get("name", "") for m in data.get("models", []))


def model_details():
    """Installed models with size, parameter count and tool support."""
    data = _api("/api/tags") or {}
    out = []
    for m in data.get("models", []):
        name = m.get("name", "")
        show = _api("/api/show", {"model": name}) or {}
        caps = show.get("capabilities")
        out.append({
            "name": name,
            "size": m.get("size", 0),
            "params": (m.get("details") or {}).get("parameter_size", ""),
            "tools": None if caps is None else "tools" in caps,
        })
    return sorted(out, key=lambda r: r["name"])


def _start_background(cmd, env=None):
    """Start a long-running helper in its own session, so Ctrl+C in a chat
    (or closing this terminal) doesn't take it down with it."""
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     stdin=subprocess.DEVNULL, start_new_session=True,
                     env={**os.environ, **(env or {})})


def _wait_for(check, seconds=30):
    for _ in range(seconds * 4):
        if check():
            return True
        time.sleep(0.25)
    return False


def context_length():
    """The context window SuperServe asks Ollama for: OLLAMA_CONTEXT_LENGTH
    if you set it yourself, else the context_length setting."""
    env = os.environ.get("OLLAMA_CONTEXT_LENGTH", "").strip()
    if env.isdigit():
        return int(env)
    return int(config.get("context_length"))


def start_ollama():
    """Start the Ollama server if needed. Returns True once it is up."""
    if is_ollama_running():
        return True
    if not cmd_instance_has_ollama():
        return False
    _start_background([_ollama_bin(), "serve"],
                      env={"OLLAMA_CONTEXT_LENGTH": str(context_length())})
    return _wait_for(is_ollama_running)


def loaded_context_length():
    """The context window of whatever model Ollama has loaded, or None."""
    data = _api("/api/ps") or {}
    for m in data.get("models", []):
        if m.get("context_length"):
            return m["context_length"]
    return None


def ensure_server(model=None):
    """Make sure Ollama is up (starting it if needed) and, if given, that the
    model is downloaded. Exits with a helpful message otherwise. A cloud
    model only needs its key; Ollama is still started if it's installed, for
    helpers and reading images."""
    ui = _ui()
    if model and providers.is_cloud(model):
        try:
            providers.check(model)
        except providers.KeyMissing as e:
            ui.console.print(f"[red]{e}[/]")
            raise SystemExit(1)
        if not is_ollama_running() and cmd_instance_has_ollama():
            start_ollama()
        return
    if not is_ollama_running():
        if not cmd_instance_has_ollama():
            ui.console.print("[red]Ollama isn't installed.[/] Run [bold]superserve setup[/].")
            raise SystemExit(1)
        with ui.console.status("Starting the model server…", spinner="dots"):
            ok = start_ollama()
        if not ok:
            ui.console.print("[red]The model server didn't start within 30s.[/] "
                             "Try [bold]superserve doctor[/].")
            raise SystemExit(1)
    actual, wanted = loaded_context_length(), context_length()
    if actual and actual != wanted:
        ui.console.print(f"[yellow]The model server is using a {actual:,}-token context window; "
                         f"your setting is {wanted:,}.[/] [dim]Apply it with: "
                         f"superserve down && superserve up[/]")
    if model:
        installed = list_models()
        if installed and model not in installed:
            ui.console.print(f"[red]The model {model} isn't downloaded.[/]")
            ui.console.print(f"  download it:    [bold]superserve models pull {model}[/]")
            ui.console.print(f"  or use another: [bold]superserve -m {installed[0]}[/]  "
                             f"[dim](installed: {', '.join(installed)})[/]")
            raise SystemExit(1)


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def cmd_chat(args):
    """Start the interactive chat (no pi required)."""
    model = _model(args)
    resume = None
    cwd = os.getcwd()
    if getattr(args, "continue_", False):
        resume = config.latest_session(cwd)
        if resume is None:
            _ui().console.print("[dim]No earlier chat in this folder; starting a new one.[/]")
    elif getattr(args, "resume", None):
        try:
            resume = config.load_session(args.resume)
        except KeyError as e:
            _ui().console.print(f"[red]{e.args[0]}[/]  [dim](see: superserve sessions)[/]")
            raise SystemExit(1)
    if resume and not getattr(args, "model", None):
        model = resume.get("model") or model
    ensure_server(model)
    auto = getattr(args, "yes", False) or bool(config.get("auto_approve"))
    from . import title
    with title.running(title.Title()):
        if _use_fullscreen(args):
            from . import tui
            session_id = tui.run(model, auto_approve=auto, resume=resume)
            _ui().console.print(f"[dim]this chat is saved as {session_id}, "
                                f"continue it with: superserve chat -c[/]")
            return
        from .chat import chat_loop
        try:
            chat_loop(model, auto_approve=auto, resume=resume)
        except KeyboardInterrupt:
            print()


def name_process(name="superserve"):
    """Call the process `superserve` instead of `python`: terminals that name
    a tab after the running program (Konsole, by default) and process lists
    (top, ps -o comm) then show that. Linux only; elsewhere nothing happens."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        PR_SET_NAME = 15
        return libc.prctl(PR_SET_NAME, name.encode()[:15], 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def _use_fullscreen(args):
    """Full screen unless asked for inline (flag or setting), or the terminal
    can't host it, or Textual isn't installed."""
    if getattr(args, "inline", False):
        return False
    if not getattr(args, "fullscreen", False) and config.get("interface") == "inline":
        return False
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        import textual  # noqa: F401
    except ImportError:
        _ui().console.print("[yellow]The full-screen chat needs the 'textual' package "
                            "(pip install textual); using the inline chat.[/]")
        return False
    return True


def cmd_ask(args):
    """One question, answer printed. Input piped in is added to the question."""
    prompt = " ".join(args.prompt or []).strip()
    piped = ""
    if not sys.stdin.isatty():
        piped = sys.stdin.read()
    if piped.strip():
        prompt = (prompt + "\n\n" if prompt else "") + piped
    if not prompt.strip():
        print('Usage: superserve ask "your question"   (or pipe text in: cat f | superserve ask "explain")')
        raise SystemExit(1)
    model = _model(args)
    if sys.stdout.isatty():
        ensure_server(model)
    elif providers.is_cloud(model):
        try:
            providers.check(model)
        except providers.KeyMissing as e:
            sys.stderr.write(f"{e}\n")
            raise SystemExit(1)
    elif not is_ollama_running() and not start_ollama():
        sys.stderr.write("The model server isn't running and couldn't be started. "
                         "Run `superserve doctor`.\n")
        raise SystemExit(1)
    from .chat import ask_once
    auto = getattr(args, "yes", False) or bool(config.get("auto_approve"))
    try:
        ask_once(model, prompt, auto_approve=auto)
    except RuntimeError as e:
        sys.stderr.write(f"⚠ {e}\n")
        raise SystemExit(1)
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)


# ---------------------------------------------------------------------------
# Server commands
# ---------------------------------------------------------------------------

def cmd_start(args):
    """Start the Ollama server (the model runtime) in the background."""
    ui = _ui()
    if is_ollama_running():
        ui.console.print(f"[green]✓[/] model server already running at {OLLAMA_ENDPOINT}")
        return
    with ui.console.status("Starting the model server…", spinner="dots"):
        ok = start_ollama()
    if ok:
        ui.console.print(f"[green]✓[/] model server running at {OLLAMA_ENDPOINT} "
                         f"[dim](context window {context_length():,} tokens)[/]")
    else:
        ui.console.print("[red]✗ the model server didn't start within 30s[/] "
                         "[dim](is Ollama installed? try superserve doctor)[/]")


def cmd_stop(args):
    """Stop the Ollama server."""
    ui = _ui()
    from . import accel
    if accel.stop_helper_server():
        ui.console.print("[green]✓[/] helper server stopped")
    # Match the process name exactly, so unrelated commands that merely
    # mention "ollama" are left alone.
    _run(["pkill", "-x", "ollama"], capture=True, check=False)
    if _wait_for(lambda: not is_ollama_running(), seconds=5):
        ui.console.print("[green]✓[/] model server stopped")
    else:
        hint = ("the Ollama app restarts it: quit Ollama from the menu bar"
                if sys.platform == "darwin"
                else "it may be a system service: try systemctl stop ollama")
        ui.console.print(f"[yellow]the model server is still answering[/] [dim]({hint})[/]")


def cmd_force_stop(args):
    """Stop every model right away and free its memory, without stopping the
    model server: for a model that is swamping the computer."""
    from . import memory
    _ui().console.print("[green]■[/] " + memory.describe(memory.force_stop(OLLAMA_ENDPOINT)))


def cmd_serve(args):
    """Start the SuperServe proxy (rewrites tool calls for pi)."""
    ui = _ui()
    if is_proxy_running():
        ui.console.print(f"[green]✓[/] pi proxy already running at {PROXY_ENDPOINT}")
        return
    script = Path(__file__).resolve().parent / "proxy.py"
    _start_background([sys.executable, str(script), "--port", "11435",
                       "--upstream", OLLAMA_ENDPOINT])
    with ui.console.status("Starting the pi proxy…", spinner="dots"):
        ok = _wait_for(is_proxy_running)
    if ok:
        ui.console.print(f"[green]✓[/] pi proxy running at {PROXY_ENDPOINT}")
    else:
        ui.console.print("[red]✗ the pi proxy didn't start within 30s[/]")


def cmd_stop_proxy(args):
    """Stop the SuperServe proxy process."""
    _run(["pkill", "-f", "superserve/proxy.py"], capture=True, check=False)
    _ui().console.print("[green]✓[/] pi proxy stopped")


def cmd_up(args):
    """Start both the model server and the tool proxy with one command."""
    cmd_start(args)
    cmd_serve(args)
    ui = _ui()
    ui.console.print()
    ui.console.print("  chat:   [bold]superserve[/]")
    ui.console.print('  ask:    [bold]superserve ask "…"[/]')
    ui.console.print("  pi:     /model → SuperServe")


def cmd_down(args):
    """Stop the proxy, the model server and accelerated generation's helper
    server, if SuperServe started one."""
    from . import accel
    cmd_stop_proxy(args)
    if accel.stop_helper_server():
        _ui().console.print("[green]✓[/] helper server stopped")
    cmd_stop(args)


def cmd_go(args):
    """Old name for `superserve`: start the server and pi proxy, then chat."""
    if start_ollama():
        cmd_serve(args)
    cmd_chat(args)


def cmd_status(args):
    """Print current runtime state."""
    ui = _ui()
    t = ui.status_table()
    running = is_ollama_running()
    installed = cmd_instance_has_ollama()
    ui.check_row(t, installed, "Ollama", _ollama_bin() if installed else "not installed",
                 "superserve setup")
    ui.check_row(t, running, "model server",
                 f"running at {OLLAMA_ENDPOINT}" if running else "not running",
                 "superserve up (chat starts it too)")
    proxy = is_proxy_running()
    ui.check_row(t, proxy if proxy else None, "pi proxy",
                 f"running at {PROXY_ENDPOINT}" if proxy else "not running (only pi needs it)")
    model = config.get("model")
    models = list_models() if running else []
    if providers.is_cloud(model):
        _cloud_model_row(ui, t, model)
    elif running:
        ui.check_row(t, model in models, "default model", model,
                     f"superserve models pull {model}")
        ui.check_row(t, None, "downloaded", ", ".join(models) or "(none)")
    else:
        ui.check_row(t, None, "default model", model)
    _context_row(ui, t, running)
    _accel_row(ui, t, models)
    _keys_row(ui, t)
    pi_cfg = AGENT_DIR / "models.json"
    pi_ok = pi_cfg.exists() and "ollama" in pi_cfg.read_text()
    ui.check_row(t, pi_ok if pi_ok else None, "pi integration",
                 "installed" if pi_ok else "not installed (superserve pi install)")
    ui.console.print(t)


def _accel_row(ui, table, models):
    """Accelerated generation: the default profile, helper model and server."""
    from . import accel
    name = config.get("accel")
    helper = accel.helper_model()
    server = accel.helper_status()
    detail = f"{name} by default · helpers on {helper}"
    if server["running"]:
        detail += f" · helper server running ({server.get('parallel', '?')} at a time)"
    if models and helper not in models and not providers.is_cloud(helper):
        ui.check_row(table, False, "accelerated gen", detail + " (not downloaded)",
                     f"superserve models pull {helper}")
    else:
        ui.check_row(table, None, "accelerated gen", detail)


def _cloud_model_row(ui, table, model):
    provider = providers.split(model)[0]
    has_key = providers.usable(provider)
    ui.check_row(table, has_key, "default model",
                 f"{model} ({providers.label(provider)}, cloud)"
                 + ("" if has_key else ": no API key"), f"superserve keys set {provider}")


def _keys_row(ui, table):
    have = [p for p in providers.known() if providers.usable(p)]
    ui.check_row(table, None, "cloud providers", ", ".join(have) if have
                 else "none ready (optional: superserve keys set openai)")


def _context_row(ui, table, running):
    """Compare the context window the loaded model has with the setting."""
    wanted = context_length()
    actual = loaded_context_length() if running else None
    if actual is None:
        ui.check_row(table, None, "context window", f"{wanted:,} tokens (setting)")
    elif actual == wanted:
        ui.check_row(table, True, "context window", f"{actual:,} tokens")
    else:
        ui.check_row(table, False, "context window",
                     f"{actual:,} tokens, setting is {wanted:,}",
                     "restart the server: superserve down && superserve up")


def _search_row(ui, t):
    url = config.get("search_url")
    if not url:
        ui.check_row(t, None, "web search", "free sources (set search_url for full web search)")
        return
    from . import web
    ok, detail = web.check_searxng(url)
    ui.check_row(t, ok, "web search", detail if ok else f"SearXNG: {detail}",
                 None if ok else "add json to search: formats in the server's settings.yml"
                 if "JSON" in detail else "check the server, or superserve config set "
                 "search_url \"\"")


def cmd_doctor(args):
    """Check that all required pieces are present, with fixes."""
    ui = _ui()
    ui.console.print("[bold]Checking SuperServe…[/]")
    t = ui.status_table()
    installed = cmd_instance_has_ollama()
    ui.check_row(t, installed, "Ollama", _ollama_bin() if installed else "not installed",
                 "superserve setup")
    running = is_ollama_running()
    ui.check_row(t, running, "model server",
                 f"running at {OLLAMA_ENDPOINT}" if running else "not running",
                 "superserve up")
    model = config.get("model")
    if providers.is_cloud(model):
        _cloud_model_row(ui, t, model)
    elif running:
        details = {m["name"]: m for m in model_details()}
        ui.check_row(t, model in details, "default model", model,
                     f"superserve models pull {model}")
        if model in details and details[model]["tools"] is False:
            ui.check_row(t, False, "tool support", f"{model} can't use tools",
                         "pick a tool-capable model: superserve models")
        for name in standard_models(model)[1:]:
            ui.check_row(t, _have(name, details), "helper model",
                         f"{name} (helpers and reading images)",
                         f"superserve models pull {name}")
    else:
        ui.check_row(t, None, "default model", f"{model} (start the server to check it)")
    _context_row(ui, t, running)
    _keys_row(ui, t)
    _search_row(ui, t)
    ui.check_row(t, is_proxy_running() or None, "pi proxy",
                 "running" if is_proxy_running() else "not running (only pi needs it)")
    pi_path = _which("pi")
    ui.check_row(t, True if pi_path else None, "pi agent", pi_path or "not found (optional)")
    pi_cfg = AGENT_DIR / "models.json"
    pi_ok = pi_cfg.exists() and "ollama" in pi_cfg.read_text()
    ui.check_row(t, pi_ok if pi_path else (pi_ok or None), "pi integration",
                 str(pi_cfg) if pi_ok else "not installed", "superserve pi install")
    try:
        import prompt_toolkit  # noqa: F401
        import rich  # noqa: F401
        ui.check_row(t, True, "terminal UI", "rich + prompt_toolkit")
    except ImportError:
        ui.check_row(t, False, "terminal UI", "packages missing", "pip install rich prompt_toolkit textual")
    ui.console.print(t)


# ---------------------------------------------------------------------------
# Models, sessions, config
# ---------------------------------------------------------------------------

def _human_size(n):
    """Binary units, labelled as such: 4.9 GiB."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit in ("GiB", "TiB") else f"{n:.0f} {unit}"
        n /= 1024


def _decimal_size(n):
    """Decimal units, as disks and file managers count: 5.2 GB."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit in ("GB", "TB") else f"{n:.0f} {unit}"
        n /= 1000


def _both_sizes(n):
    return f"{_human_size(n)} [dim]({_decimal_size(n)})[/]"


def ollama_models_dir():
    """Where Ollama keeps downloaded models, if it can be found."""
    from pathlib import Path
    candidates = [os.environ.get("OLLAMA_MODELS"), Path.home() / ".ollama" / "models",
                  "/usr/share/ollama/.ollama/models", "/var/lib/ollama/models"]
    for c in candidates:
        if c and Path(c).is_dir():
            return Path(c)
    return None


def _disk_line(models):
    total = sum(m["size"] for m in models)
    line = f"{len(models)} model{'s' if len(models) != 1 else ''}: {_both_sizes(total)}"
    where = ollama_models_dir()
    if where is not None:
        free = shutil.disk_usage(where).free
        line += f" · {_both_sizes(free)} free on that disk"
    return line


def cmd_models(args):
    """List downloaded models."""
    ui = _ui()
    ensure_server()
    from rich.table import Table
    default = config.get("model")
    details = model_details()
    if not details:
        ui.console.print("No models downloaded yet. Try: [bold]superserve models pull "
                         f"{DEFAULT_MODEL}[/]")
        return
    table = Table(box=None, padding=(0, 2), header_style="dim")
    table.add_column("", no_wrap=True)
    table.add_column("model", style="bold", overflow="fold", ratio=1)
    table.add_column("params", justify="right", no_wrap=True)
    table.add_column("size", justify="right", no_wrap=True)
    table.add_column("", justify="right", style="dim", no_wrap=True)
    table.add_column("tools", justify="center", no_wrap=True)
    biggest = max(m["size"] for m in details) or 1
    from . import memory
    ram, vram = memory.room()
    fits = (ram or 0) + (vram or 0) - memory.HEADROOM
    oversized = False
    for m in details:
        tools = {True: "[green]✓[/]", False: "[red]✗[/]", None: "[dim]?[/]"}[m["tools"]]
        bar = "█" * max(1, round(8 * m["size"] / biggest))
        size = _both_sizes(m["size"])
        if ram and m["size"] > fits:
            size += " [red]⚠[/]"
            oversized = True
        table.add_row("[cyan]●[/]" if m["name"] == default else "", m["name"],
                      m["params"], size, bar, tools)
    ui.console.print(table)
    if oversized:
        ui.console.print(f"[red]⚠[/] [dim]too big: more than this computer's memory "
                         f"({ui.fmt_bytes(ram)}{' + ' + ui.fmt_bytes(vram) + ' GPU' if vram else ''})"
                         ", so it swaps and can freeze the computer[/]")
    ui.console.print(f"[dim]{_disk_line(details)} · delete one with: "
                     "superserve models rm <name>[/]")
    ui.console.print("[dim]● default · chat and ask need a model with tools ✓ · "
                     "change the default with: superserve models use <name>[/]")


def cmd_models_pull(args):
    """Download a model (Ollama shows its own progress). Hugging Face models
    (hf.co/<user>/<repo>, or a huggingface.co link) without a :quantization
    get the best one that fits the GPU."""
    from . import hf
    name = args.name
    parsed = hf.parse(name)
    if parsed:
        name = _pick_hf_quant(*parsed)
    ensure_server()
    result = _run(["ollama", "pull", name], check=False)
    if result.returncode == 0 and parsed:
        _ui().console.print(f"[green]✓[/] downloaded as [bold]{name}[/] · "
                            f"use it with: superserve models use {name}")
    raise SystemExit(result.returncode)


def _pick_hf_quant(repo, quant):
    """The Ollama name to pull for a Hugging Face repo, saying what was picked."""
    from . import hf
    ui = _ui()
    if quant:
        return hf.ollama_name(repo, quant)
    try:
        info = hf.details(repo)
    except hf.HFError as e:
        ui.console.print(f"[yellow]couldn't look at {repo} ({e}); downloading "
                         "Ollama's pick[/]")
        return hf.ollama_name(repo)
    if not info["files"]:
        raise SystemExit(f"{repo} has no GGUF file Ollama can download (SuperServe runs "
                         "GGUF models). Find one with: superserve models search <words>")
    vram = hf.vram_bytes()
    quant, size, fits = hf.choose(info["files"], vram)
    where = (f"fits your {hf.human_size(vram)} GPU with room for the context window"
             if fits else "the smallest; it won't fit the GPU, so part runs on the CPU "
             "(slower)" if fits is False else "a good default (no GPU found)")
    ui.console.print(f"{repo}: [bold]{quant}[/] ({hf.human_size(size)}), {where}")
    if info["tools"] is False:
        ui.console.print("[yellow]its chat template has no tool calls, so it can't edit "
                         "files or run commands in chat[/]")
    return hf.ollama_name(repo, quant)


def cmd_models_search(args):
    """Find GGUF models on Hugging Face to run locally."""
    from rich.table import Table
    from . import hf
    ui = _ui()
    query = " ".join(args.query)
    try:
        found = hf.search(query, limit=args.limit)
    except hf.HFError as e:
        raise SystemExit(str(e))
    if not found:
        ui.console.print(f"No GGUF models on Hugging Face match {query!r}.")
        return
    infos = hf.describe_many([m["id"] for m in found])
    vram = hf.vram_bytes()
    table = Table(box=None, padding=(0, 2), header_style="dim")
    table.add_column("model", style="bold", overflow="fold", ratio=1)
    table.add_column("pick", justify="right", no_wrap=True)
    table.add_column("size", justify="right", no_wrap=True)
    table.add_column("tools", justify="center", no_wrap=True)
    table.add_column("downloads", justify="right", style="dim", no_wrap=True)
    for m, info in zip(found, infos):
        pick = hf.choose(info["files"], vram) if info else None
        if info and not info["files"]:
            continue  # only split files: Ollama can't pull them
        tools = {True: "[green]✓[/]", False: "[red]✗[/]", None: "[dim]?[/]"}[
            info["tools"] if info else None]
        if pick:
            quant, size, fits = pick
            size_text = hf.human_size(size) + (" [yellow](too big)[/]" if fits is False else "")
        else:
            quant, size_text = "?", ""
        table.add_row(f"hf.co/{m['id']}", quant, size_text, tools, f"{m['downloads']:,}")
    ui.console.print(table)
    gpu = f"your {hf.human_size(vram)} GPU" if vram else "a typical GPU"
    ui.console.print(f"[dim]pick: the quantization that fits {gpu} · tools ✓ needed for "
                     "chat · download with: superserve models pull hf.co/<user>/<repo>[/]")


def _in_use(name):
    """What a model is used for here, e.g. ["the default model"]."""
    roles = []
    for key, what in (("model", "the default model"),
                      ("helper_model", "accelerated generation's helpers"),
                      ("vision_model", "reading references (images)")):
        value = config.get(key)
        if value and (value == name or f"{value}:latest" == name):
            roles.append(what)
    return roles


def delete_model(name):
    """Ask Ollama to delete a model; True if it did."""
    req = urllib.request.Request(f"{OLLAMA_ENDPOINT}/api/delete",
                                 data=json.dumps({"model": name}).encode(),
                                 headers={"Content-Type": "application/json"}, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def cmd_models_rm(args):
    """Delete downloaded models to free disk space."""
    ui = _ui()
    ensure_server()
    details = {m["name"]: m for m in model_details()}
    chosen, missing = [], []
    for name in args.names:
        match = details.get(name) or details.get(f"{name}:latest")
        if not match:
            missing.append(name)
        elif match not in chosen:  # named twice: counted and deleted once
            chosen.append(match)
    for name in missing:
        ui.console.print(f"[yellow]{name} isn't downloaded[/] (see them with: superserve models)")
    if not chosen:
        raise SystemExit(1)
    total = sum(m["size"] for m in chosen)
    for m in chosen:
        ui.console.print(f"  {m['name']}  {_both_sizes(m['size'])}")
        for role in _in_use(m["name"]):
            ui.console.print(f"    [yellow]used for {role}: pick another with "
                             "superserve models use / config set[/]")
    if not args.yes:
        if not sys.stdin.isatty():
            raise SystemExit("not deleting without -y (no terminal to ask)")
        answer = input(f"Delete {'these' if len(chosen) > 1 else 'it'}, freeing up to "
                       f"{_human_size(total)} ({_decimal_size(total)})? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            ui.console.print("Nothing deleted.")
            return
    freed, failed = 0, []
    for m in chosen:
        if delete_model(m["name"]):
            freed += m["size"]
            ui.console.print(f"[green]✓[/] deleted {m['name']}")
        else:
            failed.append(m["name"])
            ui.console.print(f"[red]✗ couldn't delete {m['name']}[/]")
    if freed:
        ui.console.print(f"[dim]freed up to {_human_size(freed)} ({_decimal_size(freed)}); "
                         "models sharing files with others free less[/]")
    if failed:
        raise SystemExit(1)


def copy_model(source, destination):
    """Ask Ollama to copy a model under another name (the files are shared,
    so it takes no space). Returns None, or Ollama's error."""
    req = urllib.request.Request(f"{OLLAMA_ENDPOINT}/api/copy",
                                 data=json.dumps({"source": source,
                                                  "destination": destination}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60):
            return None
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode()).get("error") or f"Ollama said {e.code}"
        except Exception:
            return f"Ollama said {e.code}"
    except Exception as e:
        return f"couldn't reach Ollama ({e})"


def _same_model(a, b):
    """ornith:9b == ornith:9b, and qwen == qwen:latest."""
    def full(n):
        return n if ":" in n.rsplit("/", 1)[-1] else f"{n}:latest"
    return bool(a) and bool(b) and full(a) == full(b)


def _rename_everywhere(old, new):
    """Point settings, saved chats and pi's config at the new name; returns
    what was changed, e.g. ["the default model", "3 saved chats"]."""
    changed = []
    for key, what in (("model", "the default model"),
                      ("helper_model", "the helpers' model"),
                      ("vision_model", "the model that reads references")):
        if _same_model(config.get(key), old):
            config.set_value(key, new)
            changed.append(what)
    chats = 0
    for path in config.sessions_dir().glob("*.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if _same_model(record.get("model"), old):
            record["model"] = new
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
            chats += 1
    if chats:
        changed.append(f"{chats} saved chat{'s' if chats != 1 else ''}")
    pi_cfg = AGENT_DIR / "models.json"
    try:
        data = json.loads(pi_cfg.read_text())
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        hit = False
        for provider in (data.get("providers") or {}).values():
            for m in provider.get("models") or [] if isinstance(provider, dict) else []:
                if isinstance(m, dict) and _same_model(m.get("id"), old):
                    m["id"] = new
                    if m.get("name") == f"SuperServe ({old})":
                        m["name"] = f"SuperServe ({new})"
                    hit = True
        if hit:
            pi_cfg.write_text(json.dumps(data, indent=2) + "\n")
            changed.append("pi's model list")
    return changed


def cmd_models_rename(args):
    """Give a downloaded model another name."""
    ui = _ui()
    old, new = args.old, args.new.strip()
    if providers.is_cloud(old) or providers.is_cloud(new):
        raise SystemExit("cloud models are named by their provider and can't be renamed")
    ensure_server()
    names = [m["name"] for m in model_details()]
    match = next((n for n in names if _same_model(n, old)), None)
    if match is None:
        raise SystemExit(f"{old} isn't downloaded (see them with: superserve models)")
    if any(_same_model(n, new) for n in names):
        raise SystemExit(f"there's already a model called {new}; delete it first "
                         f"(superserve models rm {new}) or pick another name")
    error = copy_model(match, new)
    if error:
        raise SystemExit(f"couldn't rename it: {error}")
    names = [m["name"] for m in model_details()]
    final = next((n for n in names if _same_model(n, new)), new)
    if not delete_model(match):
        ui.console.print(f"[yellow]copied to {final}, but couldn't remove the old name "
                         f"(superserve models rm {match})[/]")
    changed = _rename_everywhere(match, final)
    ui.console.print(f"[green]✓[/] renamed {match} → [bold]{final}[/]")
    if changed:
        ui.console.print(f"[dim]also updated: {', '.join(changed)}[/]")


def cmd_models_use(args):
    """Make a model the default for chat and ask."""
    ui = _ui()
    name = args.name
    if providers.is_cloud(name):
        provider = providers.split(name)[0]
        if not providers.usable(provider):
            ui.console.print(f"[yellow]{providers.missing_key_message(name)}[/]")
    elif is_ollama_running():
        models = list_models()
        if models and name not in models:
            matches = [m for m in models if m.startswith(name)]
            if len(matches) == 1:
                name = matches[0]
            else:
                ui.console.print(f"[yellow]{name} isn't downloaded yet[/] — download it with "
                                 f"[bold]superserve models pull {name}[/]")
    config.set_value("model", name)
    ui.console.print(f"[green]✓[/] default model is now [bold]{name}[/]")
    pi_cfg = AGENT_DIR / "models.json"
    if pi_cfg.exists() and "ollama" in pi_cfg.read_text():
        ui.console.print(f"[dim]pi still uses its own setting; update it with: "
                         f"superserve pi install -m {name}[/]")


def cmd_sessions(args):
    """List saved chats."""
    ui = _ui()
    cwd = os.getcwd()
    found = config.list_sessions(cwd=None if args.all else cwd, limit=args.limit)
    if not found:
        where = "" if args.all else " in this folder (use --all for every folder)"
        ui.console.print(f"[dim]No saved chats{where}.[/]")
        return
    ui.console.print(ui.sessions_table(found, cwd))
    ui.console.print("[dim]continue one with: superserve chat -r <id>  ·  "
                     "the latest here: superserve chat -c[/]")


def cmd_config(args):
    """Show settings."""
    ui = _ui()
    from rich.table import Table
    values = config.load()
    table = Table(box=None, padding=(0, 2), header_style="dim")
    table.add_column("setting", style="cyan")
    table.add_column("value", style="bold")
    table.add_column("", style="dim")
    for key, (default, desc) in config.SETTINGS.items():
        value = values[key]
        shown = str(value).lower() if isinstance(value, bool) else str(value)
        table.add_row(key, shown, desc + ("" if value != default else "  (default)"))
    ui.console.print(table)
    ui.console.print(f"[dim]{config.config_path()}  ·  change with: superserve config set <key> <value>[/]")


def cmd_config_set(args):
    ui = _ui()
    try:
        value = config.set_value(args.key, args.value)
    except (KeyError, ValueError) as e:
        ui.console.print(f"[red]{e.args[0]}[/]")
        raise SystemExit(1)
    shown = str(value).lower() if isinstance(value, bool) else value
    ui.console.print(f"[green]✓[/] {args.key} = [bold]{shown}[/]")
    if args.key == "context_length":
        if is_ollama_running():
            ui.console.print("[yellow]The model server is running with its old setting.[/] "
                             "Apply this with: [bold]superserve down && superserve up[/]")
        pi_cfg = AGENT_DIR / "models.json"
        if pi_cfg.exists() and "ollama" in pi_cfg.read_text():
            ui.console.print("[dim]pi reads the window from its own config; update it with: "
                             "superserve pi install[/]")


def cmd_config_path(args):
    print(config.config_path())


# ---------------------------------------------------------------------------
# Setup & pi
# ---------------------------------------------------------------------------

OLLAMA_RELEASES = "https://github.com/ollama/ollama/releases"


def _install_ollama_mac():
    """macOS: Ollama through Homebrew (no sudo), or point at the app."""
    brew = _which("brew") or next((b for b in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew")
                                   if os.path.isfile(b)), None)
    if not brew:
        print("Install Ollama for macOS from https://ollama.com/download (open the app once),")
        print("or install Homebrew (https://brew.sh) and run superserve setup again.")
        return False
    print("Installing Ollama with Homebrew (brew install ollama) …")
    if subprocess.run([brew, "install", "ollama"]).returncode != 0:
        print("Homebrew couldn't install Ollama. Get it from https://ollama.com/download")
        return False
    return cmd_instance_has_ollama()


def install_ollama_locally():
    """Download Ollama's Linux build into LOCAL_OLlama_DIR (no sudo needed).
    Returns True on success."""
    import platform
    import tempfile
    arch = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(
        platform.machine().lower())
    if sys.platform == "darwin":
        return _install_ollama_mac()
    if sys.platform != "linux" or not arch:
        print("SuperServe can only download Ollama by itself on Linux and macOS.")
        print("Install it from https://ollama.com, then run: superserve setup")
        return False
    for tool in ("curl", "tar", "zstd"):
        if not _which(tool):
            print(f"Downloading Ollama needs '{tool}', which isn't installed.")
            print("Install it, or install Ollama from https://ollama.com")
            return False
    url = f"{OLLAMA_RELEASES}/latest/download/ollama-linux-{arch}.tar.zst"
    LOCAL_OLlama_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Ollama (about 1.7 GB) into {LOCAL_OLlama_DIR} …")
    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, "ollama.tar.zst")
        steps = [["curl", "-fL", "--progress-bar", "-o", archive, url],
                 ["tar", "--use-compress-program=zstd", "-xf", archive,
                  "-C", str(LOCAL_OLlama_DIR)]]
        for step in steps:
            if subprocess.run(step).returncode != 0:
                print("Ollama couldn't be downloaded. Install it from https://ollama.com")
                return False
    ok = (LOCAL_OLlama_DIR / "bin" / "ollama").is_file()
    print(f"Installed Ollama at {LOCAL_OLlama_DIR / 'bin' / 'ollama'}" if ok
          else "The download didn't contain Ollama. Install it from https://ollama.com")
    return ok


def cmd_install(args):
    """Install the Ollama backend if missing."""
    if cmd_instance_has_ollama():
        print(f"Ollama is already installed ({_ollama_bin()}).")
        return True
    print("Ollama isn't installed. Installing it for your user only (no sudo).")
    if not install_ollama_locally():
        raise SystemExit(1)
    return True


def cmd_pull(args):
    """Old name for `models pull`."""
    args.name = _model(args)
    cmd_models_pull(args)


def standard_models(model=None):
    """The models SuperServe comes with: the chat model (ornith:9b unless
    another is chosen) and the one helpers and image reading use (mimo-v2.6
    unless the settings name another). Cloud models need no download."""
    names = [model or config.get("model"), config.get("helper_model"),
             config.get("vision_model")]
    out = []
    for name in names:
        if name and not providers.is_cloud(name) and name not in out:
            out.append(name)
    return out


def _have(name, installed):
    """Whether `name` is among the installed models (":latest" may be left off)."""
    return name in installed or (":" not in name and f"{name}:latest" in installed)


def cmd_setup(args):
    """One-shot setup: install backend, pull the standard models, write pi integration."""
    model = _model(args)
    ui = _ui()
    ui.console.print("[bold]Setting up SuperServe[/]")
    if not cmd_instance_has_ollama() and not cmd_install(args):
        raise SystemExit(1)
    ensure_server()
    installed = list_models()
    for name in standard_models(model):
        if _have(name, installed):
            ui.console.print(f"[green]✓[/] {name} already downloaded")
            continue
        ui.console.print(f"Downloading {name} …")
        if _run(["ollama", "pull", name], check=False).returncode != 0:
            if name == model:
                ui.console.print(f"[red]✗ couldn't download {name}[/] [dim](try again with: "
                                 f"superserve models pull {name})[/]")
            else:
                ui.console.print(f"[yellow]couldn't download {name}[/] [dim](helpers and "
                                 "images need it; the chat works without it. Try again "
                                 f"with: superserve models pull {name})[/]")
    config.set_value("model", model)
    cmd_pi_install(args)
    cmd_serve(args)
    ui.console.print()
    cmd_doctor(args)
    ui.console.print("\n[green]Setup complete.[/] Start chatting with [bold]superserve[/].")


def cmd_pi_install(args):
    """Write the pi models.json integration pointing at SuperServe."""
    model = _model(args)
    pi_config = AGENT_DIR / "models.json"

    payload = {
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            "ollama": {
                "baseUrl": PROXY_COMPAT_ENDPOINT,
                "api": "openai-completions",
                "apiKey": "ollama",
                "models": [
                    {
                        "id": model,
                        "name": f"SuperServe ({model})",
                        "reasoning": True if "instruct" in model else False,
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                        },
                        "contextWindow": context_length(),
                        "maxTokens": 4096,
                    }
                ],
            }
        },
    }

    # Preserve any existing providers the user already had configured.
    existing = {}
    if pi_config.exists():
        try:
            existing = json.loads(pi_config.read_text())
        except json.JSONDecodeError:
            print(f"WARN: {pi_config} was not valid JSON; overwriting.")

    existing["providers"] = {**existing.get("providers", {}), "ollama": payload["providers"]["ollama"]}
    existing.setdefault("$schema", payload["$schema"])

    pi_config.parent.mkdir(parents=True, exist_ok=True)
    pi_config.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"Wrote pi integration to {pi_config}")
    _ensure_user_instructions()
    _ensure_global_command()
    print("Reload models in pi with `/reload` or restart pi, then `/model`.")


def _ensure_global_command():
    """Symlink the superserve launcher into a user-local bin dir on PATH so it
    can be run from any working directory, not just the project folder."""
    this = Path(__file__).resolve().parent.parent / "bin" / "superserve"
    if not this.is_file():
        return
    for bindir in (Path.home() / ".local" / "bin", Path("/usr/local/bin")):
        try:
            target = bindir / "superserve"
            bindir.mkdir(parents=True, exist_ok=True)
            if target.is_file() and not target.is_symlink():
                continue  # user has a real binary there; don't clobber
            if not target.exists():
                target.symlink_to(this)
                print(f"Linked superserve into {target}")
                return
            if target.is_symlink() and os.path.realpath(target) == os.path.realpath(this):
                return  # already linked here
        except OSError:
            continue


USER_INSTRUCTIONS = """# Sensible tool use for local/assistive models

Aim for the most helpful, least intrusive response:

- **Answer normal questions directly in text.** Explain, summarize, and converse in
  plain prose. Do not reach for a tool unless it genuinely helps answer the question.
- **Only use tools (`bash`, `read`, `write`, `edit`, `grep`/`find`/`ls`) when the
  task truly requires inspecting or changing code, files, or the system.** Do not
  create files or run unnecessary commands when a direct text answer is sufficient.
- If asked to "write a joke", "explain concept X", or produce a code snippet, output
  it inline in the chat rather than creating a file.
- When a tool is used, briefly summarize the result in text afterward.
"""


def _ensure_user_instructions():
    """Write user-level APPEND_SYSTEM.md so SuperServe behaves well in any dir."""
    target = AGENT_DIR / "APPEND_SYSTEM.md"
    if target.exists():
        return  # keep whatever the user already configured
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(USER_INSTRUCTIONS)
    print(f"Wrote user instructions to {target}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def cmd_models_cloud(args):
    """List the models a cloud provider offers."""
    ui = _ui()
    provider = args.provider
    if not provider:
        have = [p for p in providers.known() if providers.usable(p)]
        if not have:
            ui.console.print("No cloud API keys yet. Add one with [bold]superserve keys set "
                             "<provider>[/] (" + ", ".join(providers.PROVIDERS) + ")")
            return
        provider = have[0] if len(have) == 1 else None
        if provider is None:
            ui.console.print("Which provider? " + ", ".join(have)
                             + "  [dim](superserve models cloud <provider>)[/]")
            return
    try:
        with ui.console.status(f"Asking {providers.label(providers.canonical(provider))}…",
                               spinner="dots"):
            ids = providers.list_models(provider)
    except (ValueError, RuntimeError) as e:
        ui.console.print(f"[red]{e}[/]")
        raise SystemExit(1)
    name = providers.canonical(provider)
    for mid in ids:
        ui.console.print(f"  {name}/{mid}")
    ui.console.print(f"[dim]{len(ids)} models · use one with: superserve -m {name}/<model>, "
                     f"or make it the default: superserve models use {name}/<model>[/]")


def cmd_keys(args):
    """Show which cloud providers have API keys (never the keys themselves)."""
    ui = _ui()
    from rich.table import Table
    table = Table(box=None, padding=(0, 2), header_style="dim")
    table.add_column("provider", style="bold")
    table.add_column("")
    table.add_column("key")
    table.add_column("from", style="dim")
    for p, label, key, source in providers.summary():
        table.add_row(p, label, f"[green]{key}[/]" if key else "[dim]none[/]", source or "")
    ui.console.print(table)
    ui.console.print(f"[dim]stored in {providers.keys_path()} (only you can read it) · "
                     "add one with: superserve keys set <provider> · "
                     "use a model as: superserve -m openai/gpt-5[/]")


def cmd_keys_set(args):
    """Store an API key. Asked for without echo unless given, so it doesn't
    land in the shell history."""
    ui = _ui()
    key = args.key
    if not key and not args.url:
        import getpass
        try:
            key = getpass.getpass(f"{args.provider} API key (hidden): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(1)
        if not key:
            ui.console.print("[yellow]no key given; nothing changed[/]")
            raise SystemExit(1)
    try:
        name = providers.set_key(args.provider, key, args.url)
    except ValueError as e:
        ui.console.print(f"[red]{e}[/]")
        raise SystemExit(1)
    _key, source = providers.key_for(name)
    ui.console.print(f"[green]✓[/] {providers.label(name)} key saved"
                     + (f" ({providers.mask(key)})" if key else "")
                     + f". Use it with: [bold]superserve -m {name}/<model>[/]  "
                     f"[dim](see its models: superserve models cloud {name})[/]")
    if source and source != "keys.json":
        ui.console.print(f"[yellow]{source} is set in your environment and is used "
                         "instead of the saved key.[/]")


def cmd_keys_remove(args):
    ui = _ui()
    if providers.forget_key(args.provider):
        ui.console.print(f"[green]✓[/] removed the saved {args.provider} key")
    else:
        ui.console.print(f"[dim]no saved key for {args.provider}[/]")
    _key, source = providers.key_for(args.provider)
    if source:
        ui.console.print(f"[yellow]{source} is still set in your environment.[/]")


def cmd_providers(args):
    """List the providers: built in and custom, with address and key state."""
    ui = _ui()
    from rich.markup import escape
    from rich.table import Table
    table = Table(box=None, padding=(0, 2), header_style="dim")
    table.add_column("provider", style="bold")
    table.add_column("address")
    table.add_column("key")
    table.add_column("images", justify="center")
    for name in providers.known():
        d = providers.describe(name)
        if d["key"]:
            key = f"[green]{d['key']}[/] [dim]{d['key_from']}[/]"
        elif not d["needs_key"]:
            key = "[dim]not needed[/]"
        else:
            key = "[dim]none[/]"
        tag = "" if d["built_in"] and not d["custom"] else (
            " [cyan](custom)[/]" if not d["built_in"] else " [cyan](changed)[/]")
        url = escape(d["url"] or "")
        if d["headers"]:
            url += " [dim]+ " + ", ".join(d["headers"]) + "[/]"
        table.add_row(name + tag, url, key, {True: "✓", False: "", None: "?"}[d["vision"]])
    ui.console.print(table)
    ui.console.print("[dim]add one: superserve providers add <name> <address> · "
                     "use a model: superserve -m <provider>/<model>[/]")


def _parse_headers(items):
    out = {}
    for item in items or []:
        name, sep, value = item.partition(":")
        if not sep:
            name, sep, value = item.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"a header looks like 'Name: value' (got {item!r})")
        out[name.strip()] = value.strip()
    return out


def cmd_providers_add(args):
    """Add an OpenAI-compatible service as a provider."""
    ui = _ui()
    key = args.key
    no_key = args.no_key
    if not key and not no_key and not args.key_env and not providers.key_for(args.name)[0] \
            and sys.stdin.isatty():
        import getpass
        try:
            key = getpass.getpass(f"{args.name} API key (hidden; Enter if it needs none): "
                                  ).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(1)
        no_key = not key
    try:
        name = providers.add_provider(args.name, args.url, key=key, label=args.label,
                                      key_env=args.key_env, no_key=no_key,
                                      vision=args.vision, headers=_parse_headers(args.header))
    except ValueError as e:
        ui.console.print(f"[red]{e}[/]")
        raise SystemExit(1)
    d = providers.describe(name)
    what = "changed" if d["built_in"] else "added"
    ui.console.print(f"[green]✓[/] {what} [bold]{name}[/] at {d['url']}"
                     + (f" (key {d['key']})" if d["key"] else
                        " (no key)" if not d["needs_key"] else ""))
    if not providers.usable(name):
        env = d["key_env"]
        ui.console.print(f"[yellow]no key yet:[/] superserve keys set {name}"
                         + (f" (or set {env[0]})" if env else ""))
    ui.console.print(f"[dim]check it with: superserve providers test {name} · "
                     f"use it: superserve -m {name}/<model>[/]")


def cmd_providers_remove(args):
    ui = _ui()
    name = providers.canonical(args.name)
    built_in = name in providers.PROVIDERS
    if providers.remove_provider(name):
        ui.console.print("[green]✓[/] " + (f"{name} is back to its usual address, and its "
                                             "saved key is removed" if built_in
                                             else f"removed {name} and its saved key"))
    else:
        ui.console.print(f"[dim]{name} isn't a custom provider" +
                         (" (it's built in)" if built_in else "") + "[/]")


def cmd_providers_test(args):
    """Ask a provider for its models: shows the address and key work."""
    ui = _ui()
    name = providers.canonical(args.name)
    try:
        with ui.console.status(f"Asking {providers.label(name)}…", spinner="dots"):
            ids = providers.list_models(name)
    except (ValueError, RuntimeError) as e:
        ui.console.print(f"[red]✗ {e}[/]")
        raise SystemExit(1)
    shown = ", ".join(ids[:8]) + (f", … ({len(ids)} in all)" if len(ids) > 8 else "")
    ui.console.print(f"[green]✓[/] {providers.label(name)} works: {shown or 'no models listed'}")
    if ids:
        ui.console.print(f"[dim]use one: superserve -m {name}/{ids[0]}[/]")


def cmd_update(args):
    """Update SuperServe to the newest version, however it was installed."""
    from . import update
    ui = _ui()
    try:
        method = update.updater()
        with ui.console.status("Checking for updates…", spinner="dots"):
            status = method.status()
    except update.UpdateError as e:
        ui.console.print(f"[red]✗ {e}[/]")
        raise SystemExit(1)
    how = {"source": f"from source in {getattr(method, 'root', '')}",
           "npm": "with npm", "pip": "with pip"}[method.name]
    current, latest = update._short(status["current"]), update._short(status["latest"])
    if not status["behind"]:
        ui.console.print(f"[green]✓[/] SuperServe is up to date ({current}, installed {how})")
        return
    if status.get("unknown"):
        ui.console.print(f"Installed {how}; couldn't tell which version, so "
                         + ("there may be an update." if args.check
                            else "reinstalling the newest one."))
    elif status["changes"]:
        n = len(status["changes"])
        ui.console.print(f"[bold]{n} update{'s' * (n != 1)}[/] ({current} → {latest}):")
        for line in status["changes"][:15]:
            ui.console.print(f"  [dim]{line[:7]}[/] {line[8:]}")
        if n > 15:
            ui.console.print(f"  [dim]… and {n - 15} more[/]")
    else:
        ui.console.print(f"[bold]An update is available[/] ({current} → {latest})")
    if args.check:
        ui.console.print("[dim]install it with: superserve update[/]")
        return
    try:
        method.update(status, lambda text: ui.console.print(f"[dim]{text}[/]"))
    except update.UpdateError as e:
        ui.console.print(f"[red]✗ {e}[/]")
        raise SystemExit(1)
    if is_proxy_running():
        ui.console.print("[dim]restarting the pi proxy so it runs the new version[/]")
        cmd_stop_proxy(args)
        cmd_serve(args)
    ui.console.print("[green]✓[/] SuperServe is updated"
                     + (f" to {latest}" if status["latest"] else "")
                     + ". [dim]Chats already open keep the old version until restarted.[/]")


def _chat_options(p):
    p.add_argument("-m", "--model", default=None,
                   help="model to use (default: the configured one, see `superserve models`)")
    p.add_argument("-y", "--yes", action="store_true",
                   help="run commands and file changes without asking first")


def build_parser():
    parser = argparse.ArgumentParser(prog="superserve", add_help=False,
                                     description="SuperServe: local, zero-cost AI coding agent.")
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--version", action="version", version=f"superserve {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def add(name, func, help=None, **kw):
        p = sub.add_parser(name, help=help, description=help, **kw)
        p.set_defaults(func=func)
        return p

    p = add("chat", cmd_chat, "Chat with the agent in this folder (the default).")
    _chat_options(p)
    g = p.add_mutually_exclusive_group()
    g.add_argument("-c", "--continue", dest="continue_", action="store_true",
                   help="continue the most recent chat in this folder")
    g.add_argument("-r", "--resume", metavar="ID", help="resume a saved chat (see `sessions`)")
    look = p.add_mutually_exclusive_group()
    look.add_argument("--inline", action="store_true",
                      help="chat scrolling in the terminal instead of full screen")
    look.add_argument("--fullscreen", action="store_true",
                      help="full-screen chat (the default unless the interface setting is inline)")

    p = add("ask", cmd_ask, "Ask one question and print the answer.",
            epilog='Input piped in is added to the question: cat app.py | superserve ask "explain this"')
    _chat_options(p)
    p.add_argument("prompt", nargs="*", help="the question")

    p = add("update", cmd_update, "Update SuperServe to the newest version.")
    p.add_argument("--check", action="store_true", help="only say whether there's an update")

    add("up", cmd_up, "Start the model server and the pi proxy.")
    add("down", cmd_down, "Stop the model server and the pi proxy.")
    add("status", cmd_status, "Show what is running and installed.")
    add("doctor", cmd_doctor, "Check the whole setup and suggest fixes.")
    add("force-stop", cmd_force_stop, "Stop every model right away and free its memory.",
        aliases=["unload"])

    p = add("models", cmd_models, "List, download and choose models.")
    msub = p.add_subparsers(dest="models_command", metavar="<action>")
    msub.add_parser("list", help="list downloaded models (the default)").set_defaults(func=cmd_models)
    mp = msub.add_parser("pull", help="download a model")
    mp.add_argument("name")
    mp.set_defaults(func=cmd_models_pull)
    mp = msub.add_parser("use", help="make a model the default for chat and ask")
    mp.add_argument("name")
    mp.set_defaults(func=cmd_models_use)
    mp = msub.add_parser("rm", aliases=["remove", "delete"],
                         help="delete downloaded models to free disk space")
    mp.add_argument("names", nargs="+", metavar="name")
    mp.add_argument("-y", "--yes", action="store_true", help="don't ask first")
    mp.set_defaults(func=cmd_models_rm)
    mp = msub.add_parser("rename", aliases=["mv"], help="give a model another name")
    mp.add_argument("old")
    mp.add_argument("new")
    mp.set_defaults(func=cmd_models_rename)
    mp = msub.add_parser("search", help="find models on Hugging Face to download")
    mp.add_argument("query", nargs="+")
    mp.add_argument("--limit", type=int, default=12, help="how many to show (default 12)")
    mp.set_defaults(func=cmd_models_search)
    mp = msub.add_parser("cloud", help="list a cloud provider's models (needs its key)")
    mp.add_argument("provider", nargs="?")
    mp.set_defaults(func=cmd_models_cloud)

    p = add("providers", cmd_providers,
            "Cloud and custom model providers (any OpenAI-compatible service).")
    vsub = p.add_subparsers(dest="providers_command", metavar="<action>")
    vsub.add_parser("list", help="list providers (the default)").set_defaults(func=cmd_providers)
    vp = vsub.add_parser("add", help="add a provider, or point a built-in one elsewhere",
                         epilog="examples: superserve providers add together "
                                "https://api.together.xyz/v1 · superserve providers add "
                                "lmstudio http://localhost:1234/v1 --no-key")
    vp.add_argument("name", help="what model names start with: <name>/<model>")
    vp.add_argument("url", help="the API address, up to /v1 (before /chat/completions)")
    vp.add_argument("--key", help="the API key (asked for, hidden, if left out)")
    vp.add_argument("--no-key", action="store_true", help="it needs no key (a local server)")
    vp.add_argument("--key-env", metavar="VAR", help="read the key from this environment "
                                                     "variable")
    vp.add_argument("--header", action="append", metavar="'Name: value'",
                    help="send this header too (repeatable), e.g. 'api-key: …' for Azure")
    vp.add_argument("--label", help="a display name")
    look = vp.add_mutually_exclusive_group()
    look.add_argument("--vision", dest="vision", action="store_true", default=None,
                      help="its models can see images")
    look.add_argument("--no-vision", dest="vision", action="store_false",
                      help="its models can't see images (the default for new ones)")
    vp.set_defaults(func=cmd_providers_add)
    vp = vsub.add_parser("remove", help="remove a custom provider and its key")
    vp.add_argument("name")
    vp.set_defaults(func=cmd_providers_remove)
    vp = vsub.add_parser("test", help="check that a provider's address and key work")
    vp.add_argument("name")
    vp.set_defaults(func=cmd_providers_test)

    p = add("keys", cmd_keys, "API keys for cloud models (OpenAI, Anthropic, Gemini, …).")
    ksub = p.add_subparsers(dest="keys_command", metavar="<action>")
    ksub.add_parser("list", help="show which providers have keys (the default)"
                    ).set_defaults(func=cmd_keys)
    kp = ksub.add_parser("set", help="save a key: " + ", ".join(providers.PROVIDERS)
                         + ", or a provider added with `providers add`")
    kp.add_argument("provider")
    kp.add_argument("key", nargs="?", help="the key (asked for, hidden, if left out)")
    kp.add_argument("--url", help=argparse.SUPPRESS)  # older form of `providers add`
    kp.set_defaults(func=cmd_keys_set)
    kp = ksub.add_parser("remove", help="forget a saved key")
    kp.add_argument("provider")
    kp.set_defaults(func=cmd_keys_remove)

    p = add("sessions", cmd_sessions, "List saved chats.")
    p.add_argument("-a", "--all", action="store_true", help="include chats from every folder")
    p.add_argument("-n", "--limit", type=int, default=20, help="how many to show (default 20)")

    p = add("config", cmd_config, "Show or change settings.")
    csub = p.add_subparsers(dest="config_command", metavar="<action>")
    csub.add_parser("show", help="show settings (the default)").set_defaults(func=cmd_config)
    cp = csub.add_parser("set", help="change a setting: " + ", ".join(config.SETTINGS))
    cp.add_argument("key", choices=list(config.SETTINGS))
    cp.add_argument("value")
    cp.set_defaults(func=cmd_config_set)
    csub.add_parser("path", help="print the settings file's location").set_defaults(func=cmd_config_path)

    p = add("setup", cmd_setup, "Install Ollama, download the model, and set up pi.")
    p.add_argument("-m", "--model", default=None)

    p = add("pi", None, "Set up the pi coding agent to use SuperServe.")
    psub = p.add_subparsers(dest="pi_command", metavar="<action>", required=True)
    pp = psub.add_parser("install", help="write pi's models.json for SuperServe")
    pp.add_argument("-m", "--model", default=None)
    pp.set_defaults(func=cmd_pi_install)

    p = add("proxy", None, "Start or stop the tool-call proxy pi talks to.")
    xsub = p.add_subparsers(dest="proxy_command", metavar="<action>", required=True)
    xsub.add_parser("start", help="start the proxy").set_defaults(func=cmd_serve)
    xsub.add_parser("stop", help="stop the proxy").set_defaults(func=cmd_stop_proxy)

    # Older command names, kept working but not listed.
    add("start", cmd_start)
    add("stop", cmd_stop)
    add("serve", cmd_serve)
    add("stop-proxy", cmd_stop_proxy)
    add("install", cmd_install)
    p = add("go", cmd_go)
    _chat_options(p)
    p.add_argument("--inline", action="store_true")
    p.add_argument("--fullscreen", action="store_true")
    p = add("pull", cmd_pull)
    p.add_argument("--model", "-m", default=None)
    p = add("pi-install", cmd_pi_install)
    p.add_argument("--model", "-m", default=None)
    return parser


def main(argv=None):
    if argv is None:  # run as a program (not called from tests)
        name_process()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["help"]:
        argv = ["--help"] + argv[1:]
    # `superserve` alone, or with only chat options, opens a chat.
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version")):
        argv = ["chat"] + argv
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "help", False) and not args.command:
        _ui().print_main_help(__version__)
        return 0
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 0
    func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
