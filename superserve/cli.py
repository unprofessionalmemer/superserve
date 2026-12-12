"""Command-line entry point for SuperServe."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__

DEFAULT_MODEL = "qwen2.5-coder:14b"
OLlama_BIN_CANDIDATES = ["ollama"]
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
LOCAL_OLlama_DIR = Path(__file__).resolve().parent.parent / ".ollama"


def _which(cmd):
    return shutil.which(cmd)


def _ollama_bin():
    """Return the path to the ollama binary, preferring the user-local copy."""
    local = LOCAL_OLlama_DIR / "bin" / "ollama"
    if local.is_file():
        return str(local)
    return _which("ollama") or "ollama"


def _run(args, capture=False, check=True):
    # Substitute a properly-resolved ollama path if the first arg is 'ollama'.
    if args and args[0] == "ollama":
        args = [(_ollama_bin() if _ollama_bin() else "ollama")] + args[1:]
    print(f"  $ {' '.join(args)}")
    try:
        if capture:
            return subprocess.run(args, capture_output=True, text=True, env={**os.environ, "OLLAMA_HOST": OLLAMA_ENDPOINT})
        return subprocess.run(args, check=check, env={**os.environ, "OLLAMA_HOST": OLLAMA_ENDPOINT})
    except FileNotFoundError:
        print(f"  [ERROR] '{args[0]}' not found on PATH. Is the backend installed?")
        print("          Run `superserve install` first.")
        raise SystemExit(1)


def cmd_doctor(args):
    """Check that all required pieces are present."""
    print("=== SuperServe doctor ===")

    ollama = _ollama_bin()
    if ollama and ollama != "ollama":
        print(f"[OK]   Ollama: {ollama}")
    elif _which("ollama"):
        print(f"[OK]   Ollama: {_which('ollama')}")
    else:
        print("[MISS] Ollama is not installed. Run `superserve install` (or `ollama install`).")

    running = is_ollama_running()
    if running:
        print(f"[OK]   Ollama server: running at {OLLAMA_ENDPOINT}")
    else:
        print(f"[MISS] Ollama server is not running. Run `superserve start`.")

    if is_proxy_running():
        print(f"[OK]   tool proxy: running at {PROXY_ENDPOINT}")
    else:
        print(f"[MISS] tool proxy is not running. Run `superserve serve`.")

    if running:
        models = list_models()
        print(f"[INFO] Installed models: {', '.join(models) if models else '(none)'}")

    pi_path = _which("pi")
    print(f"[{'OK' if pi_path else 'MISS'}]   pi coding agent: {pi_path or 'not found'}")

    pi_config = AGENT_DIR / "models.json"
    if pi_config.exists() and "ollama" in pi_config.read_text():
        print(f"[OK]   pi integration: {pi_config}")
    else:
        print(f"[MISS] pi integration not installed. Run `superserve pi-install`.")


def is_ollama_running(silent=False):
    """Determine whether the local Ollama server is up by asking it directly."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"{OLLAMA_ENDPOINT}/api/tags", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def list_models():
    """Return the list of installed model tags, or empty on failure."""
    result = _run(["ollama", "list"], capture=True, check=False)
    if result.returncode != 0:
        return []
    tags = []
    for line in result.stdout.strip().splitlines():
        # First line is the header; each row starts with the NAME.
        parts = line.split()
        if parts and parts[0] not in ("NAME", ""):
            tags.append(parts[0])
    return tags


def cmd_start(args):
    """Start the Ollama server (the model runtime) in the background."""
    print(f"Starting Ollama server at {OLLAMA_ENDPOINT} ...")
    if is_ollama_running(silent=True):
        print("Ollama server is already running.")
        return
    subprocess.Popen([_ollama_bin(), "serve"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        if is_ollama_running(silent=True):
            print(f"Ollama server is running at {OLLAMA_ENDPOINT}")
            return
        time.sleep(1)
    print("Ollama server did not start within 30s; check the logs.")


def cmd_stop(args):
    """Stop the Ollama server."""
    print("Stopping Ollama server ...")
    # Best-effort: stop the daemon process.
    for pat in ("ollama serve", "'ollama serve'", "ollama"):
        _run(["pkill", "-f", pat], capture=True, check=False)


def cmd_instance_has_ollama():
    """True if an usable ollama binary exists (PATH or user-local)."""
    return (_ollama_bin() != "ollama") or _which("ollama") is not None


def cmd_install(args):
    """Install the Ollama backend if missing."""
    if cmd_instance_has_ollama():
        print(f"Ollama is already installed ({_ollama_bin()}).")
        return

    platform = sys.platform
    print(f"Installing Ollama for platform: {platform}")
    print("NOTE: Automatic install is only supported on macOS/Linux via the official script.")
    print("Run the official installer (Linux/macOS):")
    print("  curl -fsSL https://ollama.com/install.sh | sh")
    print("Then come back and run `superserve setup`.")
    if os.environ.get("SUPERSERVE_NONINTERACTIVE"):
        sys.exit(0)
    if platform in ("linux", "darwin"):
        resp = input("Run the official install script now? [y/N] ").strip().lower()
        if resp == "y":
            _run(["curl", "-fsSL", "https://ollama.com/install.sh"], check=False)


def cmd_pull(args):
    """Download the DeepSeek Coder model into Ollama."""
    model = args.model or DEFAULT_MODEL
    print(f"Pulling model {model} ...")
    _run(["ollama", "pull", model], check=False)


def cmd_setup(args):
    """One-shot setup: install backend, pull model, write pi integration."""
    model = args.model or DEFAULT_MODEL
    print("=== SuperServe setup ===")

    if not cmd_instance_has_ollama():
        cmd_install(args)

    if not is_ollama_running():
        print("Starting Ollama server ...")
        subprocess.Popen([_ollama_bin(), "serve"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Give the server time to come up.
        for _ in range(30):
            if is_ollama_running():
                break
            time.sleep(1)

    installed = list_models()
    if model not in installed:
        print(f"Pulling {model} ...")
        _run(["ollama", "pull", model], check=False)
    else:
        print(f"Model {model} already installed.")

    cmd_pi_install(args)

    print("\nStarting tool proxy ...")
    cmd_serve(args)

    print("\n=== Quick test ===")
    cmd_chat(args)
    print("\nSetup complete. Run `superserve status` to verify, then use pi.")


def cmd_pi_install(args):
    """Write the pi models.json integration pointing at SuperServe."""
    model = args.model or DEFAULT_MODEL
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
                        "contextWindow": 64000,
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
    import shutil as _shutil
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


def cmd_status(args):
    """Print current runtime state."""
    model = args.model or DEFAULT_MODEL
    print("=== SuperServe status ===")
    print(f"Model (default): {model}")

    if cmd_instance_has_ollama():
        print(f"Ollama: installed at {_ollama_bin()}")
    else:
        print("Ollama: NOT installed")

    if is_ollama_running():
        print(f"Server: running at {OLLAMA_ENDPOINT}")
        models = list_models()
        print(f"Installed models: {', '.join(models) if models else '(none)'}")
    else:
        print("Server: not running")

    if is_proxy_running():
        print(f"Proxy: running at {PROXY_ENDPOINT}")
    else:
        print(f"Proxy: not running (run `superserve serve`)")

    if (AGENT_DIR / "models.json").exists() and "ollama" in (AGENT_DIR / "models.json").read_text():
        print("pi integration: installed")
    else:
        print("pi integration: not installed")


def is_proxy_running():
    """Return True if the SuperServe proxy is listening on PROXY_ENDPOINT."""
    try:
        import urllib.request as u
        with u.urlopen(f"{PROXY_ENDPOINT}/v1/models", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def cmd_serve(args):
    """Start the SuperServe proxy (rewrites tool calls for pi)."""
    print(f"Starting SuperServe proxy at {PROXY_ENDPOINT} (-> {OLLAMA_ENDPOINT}) ...")
    if is_proxy_running():
        print("SuperServe proxy is already running.")
        return
    # Launch in background using the same python interpreter.
    import sys as _sys
    script = Path(__file__).resolve().parent / "proxy.py"
    subprocess.Popen(
        [_sys.executable, str(script), "--port", "11435", "--upstream", OLLAMA_ENDPOINT],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        if is_proxy_running():
            print(f"SuperServe proxy running at {PROXY_ENDPOINT}")
            return
        time.sleep(1)
    print("SuperServe proxy did not start within 30s; check logs.")


def cmd_stop_proxy(args):
    """Stop the SuperServe proxy process."""
    print("Stopping SuperServe proxy ...")
    _run(["pkill", "-f", "superserve/proxy.py"], capture=True, check=False)


def cmd_chat(args):
    """Start the standalone interactive chat (no pi required)."""
    model = args.model or DEFAULT_MODEL
    if not is_ollama_running(silent=True):
        print("Ollama server is not running. Run `superserve up` first.")
        sys.exit(1)
    from .chat import chat_loop
    try:
        chat_loop(model, auto_approve=getattr(args, "yes", False))
    except KeyboardInterrupt:
        print("\nbye")


def cmd_ask(args):
    """One-shot standalone query (no pi required)."""
    model = args.model or DEFAULT_MODEL
    if not args.prompt:
        print("Usage: superserve ask 'your question'")
        sys.exit(1)
    if not is_ollama_running(silent=True):
        print("Ollama server is not running. Run `superserve up` first.")
        sys.exit(1)
    from .chat import ask_once
    try:
        ask_once(model, args.prompt, auto_approve=getattr(args, "yes", False))
    except RuntimeError as e:
        print(f"  ⚠  {e}")
        sys.exit(1)


def cmd_up(args):
    """Start both the model server and the tool proxy with one command."""
    print(f"{BANNER}")
    print("Starting Ollama server and SuperServe proxy...\n")
    cmd_start(args)
    cmd_serve(args)
    print(f"\n{BANNER}")
    print("All components are up:")
    print(f"  • Ollama engine   {OLLAMA_ENDPOINT}")
    print(f"  • tool proxy      {PROXY_ENDPOINT}")
    print(f"  • pi endpoint     {PROXY_COMPAT_ENDPOINT}")
    print()
    print("  Start a chat:    superserve chat")
    print("  Ask a question:  superserve ask 'hi'")
    print("  Use with pi:     /model -> SuperServe")


def cmd_down(args):
    """Stop both the proxy and the model server."""
    print("Stopping SuperServe...")
    cmd_stop_proxy(args)
    cmd_stop(args)
    print("All components stopped. See you next time!")


def cmd_go(args):
    """Start everything and drop straight into a chat."""
    # Bring the server and proxy up (quietly, without the full banner) then chat.
    cmd_start(args)
    cmd_serve(args)
    print()
    cmd_chat(args)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="superserve",
        description="SuperServe - local zero-cost AI coding assistant.",
    )
    parser.add_argument("--version", action="version", version=f"superserve {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("doctor", help="Check the whole setup.")

    p_start = sub.add_parser("start", help="Start the Ollama model server.")
    p_start.set_defaults(func=cmd_start)

    sub.add_parser("stop", help="Stop the Ollama model server.")

    p_install = sub.add_parser("install", help="Install the Ollama backend.")
    p_install.set_defaults(func=cmd_install)

    p_pull = sub.add_parser("pull", help="Download the model.")
    p_pull.add_argument("--model", default=DEFAULT_MODEL)
    p_pull.set_defaults(func=cmd_pull)

    p_pi = sub.add_parser("pi-install", help="Write the pi models.json integration.")
    p_pi.add_argument("--model", default=DEFAULT_MODEL)
    p_pi.set_defaults(func=cmd_pi_install)

    p_setup = sub.add_parser("setup", help="Full one-shot setup (backend + model + pi).")
    p_setup.add_argument("--model", default=DEFAULT_MODEL)
    p_setup.set_defaults(func=cmd_setup)

    p_status = sub.add_parser("status", help="Show runtime status.")
    p_status.add_argument("--model", default=DEFAULT_MODEL)
    p_status.set_defaults(func=cmd_status)

    p_serve = sub.add_parser("serve", help="Start the tool-call proxy for pi.")
    p_serve.set_defaults(func=cmd_serve)

    sub.add_parser("stop-proxy", help="Stop the tool-call proxy.")

    p_up = sub.add_parser("up", help="Start the server + proxy together (one command).")
    p_up.add_argument("--model", default=DEFAULT_MODEL)
    p_up.set_defaults(func=cmd_up)

    p_down = sub.add_parser("down", help="Stop the server + proxy together.")
    p_down.set_defaults(func=cmd_down)

    p_go = sub.add_parser("go", help="Start everything and begin a chat.")
    p_go.add_argument("--model", default=DEFAULT_MODEL)
    p_go.add_argument("-y", "--yes", action="store_true",
                      help="Run commands and file changes without asking first.")
    p_go.set_defaults(func=cmd_go)

    p_ask = sub.add_parser("ask", help="One-shot standalone query (no pi).")
    p_ask.add_argument("--model", default=DEFAULT_MODEL)
    p_ask.add_argument("-y", "--yes", action="store_true",
                      help="Run commands and file changes without asking first.")
    p_ask.add_argument("prompt", nargs="?", default=None)
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Interactive chat (no pi required).")
    p_chat.add_argument("--model", default=DEFAULT_MODEL)
    p_chat.add_argument("-y", "--yes", action="store_true",
                      help="Run commands and file changes without asking first.")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)

    # Give top-level commands with no subcommand a default action.
    handlers = {
        "start": cmd_start,
        "stop": cmd_stop,
        "install": cmd_install,
        "pull": cmd_pull,
        "pi-install": cmd_pi_install,
        "setup": cmd_setup,
        "status": cmd_status,
        "serve": cmd_serve,
        "stop-proxy": cmd_stop_proxy,
        "up": cmd_up,
        "down": cmd_down,
        "go": cmd_go,
        "ask": cmd_ask,
        "chat": cmd_chat,
        "doctor": cmd_doctor,
    }
    func = getattr(args, "func", None)
    if func is None:
        func = handlers.get(args.command)
    if func is None:
        parser.print_help()
        sys.exit(0)
    func(args)
