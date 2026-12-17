"""Basic tests for the SuperServe CLI."""
import json
from pathlib import Path

from superserve.cli import DEFAULT_MODEL, PROXY_COMPAT_ENDPOINT


def _run_pi_install(tmp_path):
    """Run the real pi-install logic with a temp AGENT_DIR, then return the config path."""
    import superserve.cli as cli

    old = cli.AGENT_DIR
    cli.AGENT_DIR = tmp_path
    try:
        cli.cmd_pi_install(type("A", (), {"model": DEFAULT_MODEL}))
        return tmp_path / "models.json"
    finally:
        cli.AGENT_DIR = old


def test_pi_install_creates_config(tmp_path):
    path = _run_pi_install(tmp_path)
    assert path.exists()
    data = json.loads(path.read_text())
    prov = data["providers"]["ollama"]
    assert prov["baseUrl"] == PROXY_COMPAT_ENDPOINT
    assert prov["api"] == "openai-completions"
    assert prov["models"][0]["id"] == DEFAULT_MODEL
    assert prov["models"][0]["cost"]["input"] == 0
    assert prov["models"][0]["cost"]["output"] == 0


def test_pi_install_merges_existing(tmp_path):
    path = _run_pi_install(tmp_path)
    data = json.loads(path.read_text())
    data["providers"]["claude"] = {"baseUrl": "https://example.com"}
    path.write_text(json.dumps(data))

    _run_pi_install(tmp_path)
    data2 = json.loads(path.read_text())
    assert "claude" in data2["providers"]
    assert "ollama" in data2["providers"]


def test_pi_install_respects_model_flag(tmp_path):
    import superserve.cli as cli

    old = cli.AGENT_DIR
    cli.AGENT_DIR = tmp_path
    try:
        cli.cmd_pi_install(type("A", (), {"model": "qwen2.5-coder:7b"}))
        data = json.loads((tmp_path / "models.json").read_text())
        assert data["providers"]["ollama"]["models"][0]["id"] == "qwen2.5-coder:7b"
    finally:
        cli.AGENT_DIR = old


# ---- command line ----

import pytest
from unittest import mock

import superserve.cli as cli


def _parsed(argv):
    """What main() would run for argv, without running it."""
    parser = cli.build_parser()
    argv = list(argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version")):
        argv = ["chat"] + argv
    args = parser.parse_args(argv)
    return args.func.__name__, args


def test_no_command_means_chat():
    assert _parsed([])[0] == "cmd_chat"
    name, args = _parsed(["-m", "qwen2.5-coder:7b", "-y"])
    assert name == "cmd_chat" and args.model == "qwen2.5-coder:7b" and args.yes


def test_chat_continue_and_resume():
    assert _parsed(["chat", "-c"])[1].continue_
    assert _parsed(["chat", "-r", "abc"])[1].resume == "abc"
    with pytest.raises(SystemExit):
        _parsed(["chat", "-c", "-r", "abc"])


def test_ask_joins_words():
    name, args = _parsed(["ask", "what", "is", "this"])
    assert name == "cmd_ask" and args.prompt == ["what", "is", "this"]


def test_grouped_commands():
    assert _parsed(["models"])[0] == "cmd_models"
    assert _parsed(["models", "pull", "x"])[0] == "cmd_models_pull"
    assert _parsed(["models", "use", "x"])[0] == "cmd_models_use"
    assert _parsed(["config", "set", "model", "x"])[0] == "cmd_config_set"
    assert _parsed(["pi", "install"])[0] == "cmd_pi_install"
    assert _parsed(["proxy", "stop"])[0] == "cmd_stop_proxy"


def test_old_command_names_still_work():
    for old, func in [("start", "cmd_start"), ("serve", "cmd_serve"), ("go", "cmd_go"),
                      ("stop-proxy", "cmd_stop_proxy"), ("pi-install", "cmd_pi_install")]:
        assert _parsed([old])[0] == func


def test_main_help_lists_groups(capsys):
    from rich.console import Console
    import io
    buf = io.StringIO()
    with mock.patch("superserve.ui.console", Console(file=buf, width=100)):
        assert cli.main(["--help"]) == 0
    out = buf.getvalue()
    for word in ("Chat", "Models", "models pull", "sessions", "chat -c"):
        assert word in out
    assert "stop-proxy" not in out  # old names are hidden


def test_model_falls_back_to_config():
    from superserve import config
    config.set_value("model", "configured:1b")
    assert cli._model(type("A", (), {"model": None})()) == "configured:1b"
    assert cli._model(type("A", (), {"model": "flag:2b"})()) == "flag:2b"


def test_models_use_saves_default():
    from superserve import config
    with mock.patch.object(cli, "is_ollama_running", lambda: False):
        cli.cmd_models_use(type("A", (), {"name": "qwen2.5-coder:7b"})())
    assert config.get("model") == "qwen2.5-coder:7b"


def test_start_ollama_passes_context_window(monkeypatch):
    from superserve import config
    config.set_value("context_length", "12k")
    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    started = {}
    with mock.patch.object(cli, "is_ollama_running", side_effect=[False, True]), \
         mock.patch.object(cli, "cmd_instance_has_ollama", lambda: True), \
         mock.patch.object(cli.subprocess, "Popen",
                           lambda cmd, **kw: started.update(cmd=cmd, env=kw["env"])):
        assert cli.start_ollama()
    assert started["cmd"][-1] == "serve"
    assert started["env"]["OLLAMA_CONTEXT_LENGTH"] == "12288"


def test_own_ollama_context_env_wins(monkeypatch):
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "32768")
    assert cli.context_length() == 32768


def test_pi_install_uses_real_context_window(tmp_path, monkeypatch):
    from superserve import config
    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    config.set_value("context_length", "16384")
    path = _run_pi_install(tmp_path)
    data = json.loads(path.read_text())
    assert data["providers"]["ollama"]["models"][0]["contextWindow"] == 16384


def test_doctor_flags_context_mismatch(monkeypatch):
    from rich.console import Console
    import io
    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    buf = io.StringIO()
    from superserve import ui
    t = ui.status_table()
    with mock.patch.object(cli, "loaded_context_length", lambda: 4096):
        cli._context_row(ui, t, running=True)
    Console(file=buf, width=150).print(t)
    out = buf.getvalue()
    assert "4,096 tokens, setting is 49,152" in out and "superserve down" in out


# -- the name in the terminal tab ---------------------------------------------------
def test_the_process_is_called_superserve(tmp_path):
    """Konsole names a tab after the running program: that was "python"."""
    import subprocess
    import sys
    script = ("from superserve import cli\n"
              "ok = cli.name_process()\n"
              "print(ok, open('/proc/self/comm').read().strip())")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         cwd=str(tmp_path), env={**__import__("os").environ,
                                                 "PYTHONPATH": str(Path(cli.__file__).resolve().parent.parent)}).stdout
    if sys.platform.startswith("linux"):
        assert out.split() == ["True", "superserve"]


def test_terminal_title_is_set_and_put_back():
    import io

    class Tty(io.StringIO):
        def isatty(self):
            return True

    stream = Tty()
    with cli.terminal_title("SuperServe · my\x07proj", stream=stream):
        assert stream.getvalue() == "\x1b[22;0t\x1b]0;SuperServe · myproj\x07"
    assert stream.getvalue().endswith("\x1b[23;0t")
    piped = io.StringIO()  # not a terminal: nothing written
    with cli.terminal_title("x", stream=piped):
        pass
    assert piped.getvalue() == ""
