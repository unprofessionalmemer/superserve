"""Basic tests for the SuperServe CLI."""
import json
from pathlib import Path
from types import SimpleNamespace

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


# -- model sizes and deleting models -------------------------------------------------
GIB = 1024 ** 3
MODELS = [{"name": "big:14b", "size": int(8.4 * GIB), "params": "14.8B", "tools": True},
          {"name": "ornith:9b", "size": int(5.2 * GIB), "params": "9.0B", "tools": True},
          {"name": "old:latest", "size": int(4.4 * GIB), "params": "7.6B", "tools": False}]


def test_sizes_say_which_unit():
    assert cli._human_size(int(5.2 * GIB)) == "5.2 GiB"
    assert cli._decimal_size(int(5.2 * GIB)) == "5.6 GB"
    assert cli._human_size(3 * 1024 ** 2) == "3 MiB"


def test_models_list_shows_gib_gb_and_the_total(capsys, monkeypatch, isolated_dirs):
    monkeypatch.setattr(cli, "ensure_server", lambda: None)
    monkeypatch.setattr(cli, "model_details", lambda: MODELS)
    monkeypatch.setattr(cli, "ollama_models_dir", lambda: None)
    cli.cmd_models(None)
    out = capsys.readouterr().out
    assert "8.4 GiB (9.0 GB)" in out and "5.2 GiB (5.6 GB)" in out
    assert "3 models: 18.0 GiB (19.3 GB)" in out
    assert "superserve models rm" in out


def _rm(monkeypatch, names, yes=True, answer="y"):
    deleted = []
    monkeypatch.setattr(cli, "ensure_server", lambda: None)
    monkeypatch.setattr(cli, "model_details", lambda: MODELS)
    monkeypatch.setattr(cli, "delete_model", lambda name: deleted.append(name) or True)
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    cli.cmd_models_rm(SimpleNamespace(names=names, yes=yes))
    return deleted


def test_rm_deletes_and_says_how_much_was_freed(capsys, monkeypatch, isolated_dirs):
    assert _rm(monkeypatch, ["big:14b", "old"]) == ["big:14b", "old:latest"]
    out = capsys.readouterr().out
    assert "deleted big:14b" in out and "freed up to 12.8 GiB (13.7 GB)" in out


def test_rm_asks_first_and_no_keeps_everything(capsys, monkeypatch, isolated_dirs):
    assert _rm(monkeypatch, ["big:14b"], yes=False, answer="n") == []
    assert "Nothing deleted" in capsys.readouterr().out
    assert _rm(monkeypatch, ["big:14b"], yes=False, answer="y") == ["big:14b"]


def test_rm_warns_when_the_model_is_in_use(capsys, monkeypatch, isolated_dirs):
    from superserve import config
    config.set_value("model", "ornith:9b")
    _rm(monkeypatch, ["ornith:9b"])
    assert "used for the default model" in capsys.readouterr().out


def test_rm_of_a_model_that_isnt_there(capsys, monkeypatch, isolated_dirs):
    with pytest.raises(SystemExit):
        _rm(monkeypatch, ["nope:1b"])
    assert "nope:1b isn't downloaded" in capsys.readouterr().out


def test_rm_is_parsed_with_its_aliases():
    for word in ("rm", "remove", "delete"):
        args = cli.build_parser().parse_args(["models", word, "a:1b", "b:2b", "-y"])
        assert args.func is cli.cmd_models_rm and args.names == ["a:1b", "b:2b"] and args.yes


# -- renaming models ------------------------------------------------------------------
def _rename(monkeypatch, tmp_path, old, new, names=("hf.co/a/b-GGUF:Q4_K_M", "ornith:9b")):
    state = {"names": list(names), "copied": [], "deleted": []}
    monkeypatch.setattr(cli, "ensure_server", lambda: None)
    monkeypatch.setattr(cli, "model_details", lambda: [{"name": n, "size": 1, "params": "",
                                                        "tools": True} for n in state["names"]])

    def copy(src, dst):
        state["copied"].append((src, dst))
        state["names"].append(dst if ":" in dst else dst + ":latest")
    monkeypatch.setattr(cli, "copy_model", copy)
    monkeypatch.setattr(cli, "delete_model", lambda n: state["deleted"].append(n)
                        or state["names"].remove(n) or True)
    monkeypatch.setattr(cli, "AGENT_DIR", tmp_path / "pi")
    cli.cmd_models_rename(SimpleNamespace(old=old, new=new))
    return state


def test_rename_copies_then_removes_the_old_name(capsys, monkeypatch, tmp_path, isolated_dirs):
    state = _rename(monkeypatch, tmp_path, "hf.co/a/b-GGUF:Q4_K_M", "coder")
    assert state["copied"] == [("hf.co/a/b-GGUF:Q4_K_M", "coder")]
    assert state["deleted"] == ["hf.co/a/b-GGUF:Q4_K_M"]
    assert "renamed hf.co/a/b-GGUF:Q4_K_M → coder:latest" in capsys.readouterr().out


def test_rename_updates_settings_saved_chats_and_pi(capsys, monkeypatch, tmp_path, isolated_dirs):
    from superserve import config
    config.set_value("model", "ornith:9b")
    config.set_value("vision_model", "ornith:9b")
    config.save_session("s1", "ornith:9b", "/w", [{"role": "user", "content": "hi"}])
    config.save_session("s2", "other:1b", "/w", [{"role": "user", "content": "hi"}])
    pi = tmp_path / "pi"
    pi.mkdir()
    (pi / "models.json").write_text(json.dumps({"providers": {"ollama": {"models": [
        {"id": "ornith:9b", "name": "SuperServe (ornith:9b)"}]}}}))
    _rename(monkeypatch, tmp_path, "ornith:9b", "fast:9b")
    assert config.get("model") == "fast:9b" and config.get("vision_model") == "fast:9b"
    assert config.load_session("s1")["model"] == "fast:9b"
    assert config.load_session("s2")["model"] == "other:1b"
    pi_model = json.loads((pi / "models.json").read_text())["providers"]["ollama"]["models"][0]
    assert pi_model == {"id": "fast:9b", "name": "SuperServe (fast:9b)"}
    out = capsys.readouterr().out
    assert "the default model" in out and "1 saved chat" in out and "pi's model list" in out


def test_rename_refuses_a_taken_name_a_missing_model_and_cloud_models(monkeypatch, tmp_path,
                                                                       isolated_dirs):
    with pytest.raises(SystemExit, match="already a model called ornith:9b"):
        _rename(monkeypatch, tmp_path, "hf.co/a/b-GGUF:Q4_K_M", "ornith:9b")
    with pytest.raises(SystemExit, match="isn't downloaded"):
        _rename(monkeypatch, tmp_path, "nope:1b", "x")
    with pytest.raises(SystemExit, match="cloud models"):
        _rename(monkeypatch, tmp_path, "openai/gpt-5", "x")


def test_rename_is_parsed():
    for word in ("rename", "mv"):
        args = cli.build_parser().parse_args(["models", word, "a:1b", "b"])
        assert args.func is cli.cmd_models_rename and (args.old, args.new) == ("a:1b", "b")


# -- macOS ------------------------------------------------------------------------------
def test_ollama_is_found_in_the_mac_app_and_homebrew(monkeypatch, tmp_path):
    app = tmp_path / "Ollama.app" / "Contents" / "Resources" / "ollama"
    app.parent.mkdir(parents=True)
    app.write_text("#!/bin/sh\n")
    app.chmod(0o755)
    monkeypatch.setattr(cli, "LOCAL_OLlama_DIR", tmp_path / "none")
    monkeypatch.setattr(cli, "_which", lambda name: None)
    monkeypatch.setattr(cli, "OLLAMA_ELSEWHERE", (str(tmp_path / "brew" / "ollama"), str(app)))
    assert cli._ollama_bin() == str(app)
    assert cli.cmd_instance_has_ollama()


def test_setup_on_a_mac_installs_ollama_with_homebrew(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "_which", lambda name: "/opt/homebrew/bin/brew" if name == "brew" else None)
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: ran.append(cmd)
                        or SimpleNamespace(returncode=0))
    monkeypatch.setattr(cli, "cmd_instance_has_ollama", lambda: True)
    assert cli.install_ollama_locally() is True
    assert ran == [["/opt/homebrew/bin/brew", "install", "ollama"]]


def test_setup_on_a_mac_without_homebrew_points_at_the_app(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "_which", lambda name: None)
    monkeypatch.setattr(cli.os.path, "isfile", lambda p: False)
    assert cli.install_ollama_locally() is False
    assert "ollama.com/download" in capsys.readouterr().out


# -- the models SuperServe comes with --------------------------------------------------
def _setup(monkeypatch, installed, fail=()):
    import subprocess
    pulls = []

    def run(cmd, capture=False, check=True):
        pulls.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 1 if cmd[-1] in fail else 0)
    monkeypatch.setattr(cli, "cmd_instance_has_ollama", lambda: True)
    monkeypatch.setattr(cli, "ensure_server", lambda: None)
    monkeypatch.setattr(cli, "list_models", lambda: list(installed))
    monkeypatch.setattr(cli, "_run", run)
    for name in ("cmd_pi_install", "cmd_serve", "cmd_doctor"):
        monkeypatch.setattr(cli, name, lambda args: None)
    return pulls


def test_setup_downloads_ornith_and_mimo(monkeypatch, capsys):
    from superserve import config
    pulls = _setup(monkeypatch, installed=[])
    cli.main(["setup"])
    assert pulls == ["ornith:9b", "mimo-v2.6"]
    assert config.get("model") == "ornith:9b"


def test_setup_skips_what_is_there(monkeypatch, capsys):
    pulls = _setup(monkeypatch, installed=["ornith:9b", "mimo-v2.6:latest"])
    cli.main(["setup"])
    assert pulls == [] and capsys.readouterr().out.count("already downloaded") == 2


def test_setup_with_another_model_and_a_failed_helper(monkeypatch, capsys):
    from superserve import config
    pulls = _setup(monkeypatch, installed=[], fail={"mimo-v2.6"})
    cli.main(["setup", "-m", "qwen2.5-coder:7b"])
    assert pulls == ["qwen2.5-coder:7b", "mimo-v2.6"]
    out = " ".join(capsys.readouterr().out.split())
    assert "the chat works without it" in out and config.get("model") == "qwen2.5-coder:7b"


def test_cloud_helpers_need_no_download(monkeypatch):
    from superserve import config
    config.set_value("helper_model", "openai/gpt-5-mini")
    config.set_value("vision_model", "openai/gpt-5-mini")
    assert cli.standard_models() == ["ornith:9b"]


def test_doctor_checks_the_helpers_model(monkeypatch, capsys):
    monkeypatch.setattr(cli, "cmd_instance_has_ollama", lambda: True)
    monkeypatch.setattr(cli, "is_ollama_running", lambda: True)
    monkeypatch.setattr(cli, "is_proxy_running", lambda: False)
    monkeypatch.setattr(cli, "model_details", lambda: [
        {"name": "ornith:9b", "size": 1, "params": "9B", "tools": True}])
    for name in ("_context_row", "_keys_row", "_search_row"):
        monkeypatch.setattr(cli, name, lambda *a: None)
    cli.cmd_doctor(None)
    out = " ".join(capsys.readouterr().out.split())
    assert "helper model" in out and "superserve models pull mimo-v2.6" in out
