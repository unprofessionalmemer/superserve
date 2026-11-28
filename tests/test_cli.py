"""Basic tests for the SuperServe CLI."""
import json

from superserve.cli import DEFAULT_MODEL, OLLAMA_COMPAT_ENDPOINT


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
    assert prov["baseUrl"] == OLLAMA_COMPAT_ENDPOINT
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
        cli.cmd_pi_install(type("A", (), {"model": "deepseek-coder:6.7b-instruct"}))
        data = json.loads((tmp_path / "models.json").read_text())
        assert data["providers"]["ollama"]["models"][0]["id"] == "deepseek-coder:6.7b-instruct"
    finally:
        cli.AGENT_DIR = old
