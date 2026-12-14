"""Cloud models with API keys."""
import io
import json
import os
import stat
from unittest import mock

import pytest

from superserve import chat, cli, providers, references


def _sse(text):
    body = (f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\n"
            "data: [DONE]\n\n")
    return io.BytesIO(body.encode())


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# -- names and keys -------------------------------------------------------------
def test_model_names_pick_the_provider():
    assert providers.split("openai/gpt-5") == ("openai", "gpt-5")
    assert providers.split("Claude/claude-sonnet-5-5") == ("anthropic", "claude-sonnet-5-5")
    assert providers.split("openrouter/meta-llama/llama-4") == ("openrouter", "meta-llama/llama-4")
    # Ollama names, including namespaced ones, stay local.
    assert providers.split("ornith:9b") == (None, "ornith:9b")
    assert providers.split("hf.co/someone/model:Q4") == (None, "hf.co/someone/model:Q4")
    assert not providers.is_cloud("huihui_ai/qwen3:8b")


def test_keys_are_saved_privately_and_never_shown_whole():
    providers.set_key("openai", "sk-test-1234567890abcd")
    path = providers.keys_path()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert providers.key_for("openai") == ("sk-test-1234567890abcd", "keys.json")
    row = [r for r in providers.summary() if r[0] == "openai"][0]
    assert row[2] == "sk-…abcd" and "1234567890" not in row[2]
    assert providers.remove_key("openai")
    assert providers.key_for("openai") == (None, None)


def test_environment_key_wins(monkeypatch):
    providers.set_key("anthropic", "saved-key-000000000")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key-11111111111")
    assert providers.key_for("anthropic") == ("env-key-11111111111", "ANTHROPIC_API_KEY")


def test_unknown_provider_needs_an_address():
    with pytest.raises(ValueError, match="--url"):
        providers.set_key("together", "k")
    providers.set_key("together", "tk-0000000000000", url="https://api.together.xyz/v1/")
    assert providers.split("together/llama") == ("together", "llama")
    url, headers, body = providers.route("x", {"model": "together/llama", "messages": []})
    assert url == "https://api.together.xyz/v1/chat/completions"
    assert headers["Authorization"] == "Bearer tk-0000000000000"


# -- requests -------------------------------------------------------------------
def test_ollama_requests_are_untouched():
    payload = {"model": "ornith:9b", "messages": [{"role": "user", "content": "hi"}]}
    assert providers.route("http://h/v1/chat/completions", payload) == (
        "http://h/v1/chat/completions", {}, payload)


def test_cloud_request_goes_to_the_provider_with_the_key_and_clean_messages():
    providers.set_key("openai", "sk-test-1234567890abcd")
    payload = chat._make_request("openai/gpt-5", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi", "references": [], "extra": 1},
        {"role": "assistant", "content": ""},
    ], True, max_tokens=50)
    url, headers, body = providers.route("http://127.0.0.1:11434/v1/chat/completions", payload)
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test-1234567890abcd"
    assert body["model"] == "gpt-5"
    assert body["messages"][1] == {"role": "user", "content": "hi"}
    assert body["messages"][2]["content"]  # never empty
    assert body["max_completion_tokens"] == 50 and "max_tokens" not in body
    assert body["tools"]


def test_anthropic_gets_its_own_key_header():
    providers.set_key("anthropic", "ak-0000000000000")
    _url, headers, _ = providers.route("", {"model": "anthropic/claude-x", "messages": []})
    assert headers["x-api-key"] == "ak-0000000000000"
    assert "anthropic-version" in headers


def test_missing_key_says_how_to_add_one():
    with pytest.raises(providers.KeyMissing, match="superserve keys set openai"):
        providers.route("", {"model": "openai/gpt-5", "messages": []})


def test_an_agent_turn_with_a_cloud_model():
    providers.set_key("groq", "gk-0000000000000")
    sent = []

    def fake_open(url, payload, headers=None, provider=None):
        sent.append((url, payload, headers, provider))
        return _sse("Hello from the cloud")

    history = [{"role": "user", "content": "hi"}]
    with mock.patch.object(chat, "_open", fake_open):
        reply = chat.agent_turn("http://127.0.0.1:11434", "groq/llama-x", history)
    assert reply == "Hello from the cloud"
    url, payload, headers, provider = sent[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert payload["model"] == "llama-x" and provider == "groq"
    assert headers["Authorization"] == "Bearer gk-0000000000000"


def test_provider_errors_say_what_to_do():
    import urllib.error
    providers.set_key("openai", "sk-bad-000000000000")
    err = urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(
        json.dumps({"error": {"message": "Incorrect API key"}}).encode()))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError) as e:
            chat._open("https://api.openai.com/v1/chat/completions", {}, {}, "openai")
    assert "Incorrect API key" in str(e.value) and "superserve keys set openai" in str(e.value)


# -- what cloud models can do --------------------------------------------------
def test_cloud_capabilities_need_no_ollama():
    with mock.patch("urllib.request.urlopen", side_effect=AssertionError("no lookups")):
        assert "vision" in chat.model_capabilities("h", "openai/gpt-5")
        assert "vision" not in chat.model_capabilities("h", "deepseek/deepseek-chat")
        assert "thinking" in chat.model_capabilities("h", "groq/x")  # no plan prompt
        assert chat.model_runtime("h", "openai/gpt-5") is None


def test_cloud_vision_model_reads_references(tmp_path):
    providers.set_key("openai", "sk-test-1234567890abcd")
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 8 + b"IHDR" + (4).to_bytes(4, "big") * 2)
    ref = references.from_file(str(png))
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data)
        return _Resp(json.dumps({"choices": [{"message": {"content": "A red box"}}]}).encode())

    with mock.patch("superserve.config.get", return_value="openai/gpt-5-mini"), \
            mock.patch("urllib.request.urlopen", fake_urlopen):
        assert references.describe("http://ollama", ref) == "A red box"
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    parts = seen["body"]["messages"][0]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


# -- chat and command line ---------------------------------------------------------
def test_slash_model_switches_to_a_cloud_model():
    session = chat.ChatSession("ornith:9b")
    said = []
    chat._handle_slash("/model openai/gpt-5", session, said.append)
    assert session.model == "ornith:9b" and "keys set openai" in said[-1]
    providers.set_key("openai", "sk-test-1234567890abcd")
    chat._handle_slash("/model openai/gpt-5", session, said.append)
    assert session.model == "openai/gpt-5"


def test_keys_set_reads_the_key_hidden(capsys):
    with mock.patch("getpass.getpass", return_value="sk-typed-00000000000"):
        cli.main(["keys", "set", "openai"])
    assert providers.key_for("openai")[0] == "sk-typed-00000000000"
    cli.main(["keys"])
    out = capsys.readouterr().out
    assert "sk-typed-00000000000" not in out and "sk-…0000" in out


def test_chat_with_a_cloud_model_needs_no_downloaded_model():
    providers.set_key("openai", "sk-test-1234567890abcd")
    with mock.patch.object(cli, "is_ollama_running", return_value=False), \
            mock.patch.object(cli, "cmd_instance_has_ollama", return_value=False), \
            mock.patch.object(cli, "list_models", side_effect=AssertionError):
        cli.ensure_server("openai/gpt-5")  # no exit
    with pytest.raises(SystemExit):
        cli.ensure_server("anthropic/claude-x")


def test_models_cloud_lists_the_providers_models(capsys):
    providers.set_key("gemini", "gm-0000000000000")
    body = json.dumps({"data": [{"id": "models/gemini-3-pro"}, {"id": "models/gemini-3-flash"}]})
    with mock.patch("urllib.request.urlopen", return_value=_Resp(body.encode())):
        cli.main(["models", "cloud", "google"])
    out = capsys.readouterr().out
    assert "gemini/gemini-3-flash" in out and "gemini/gemini-3-pro" in out


def test_cloud_helpers_leave_the_gpu_alone():
    from superserve import accel
    with mock.patch.object(accel, "ensure_helper_server", side_effect=AssertionError), \
            mock.patch.object(accel, "unload", side_effect=AssertionError):
        with accel.Helpers(accel.profile("accelerated"), "http://main",
                           ["openai/gpt-5-mini"]) as helpers:
            assert helpers.host == "http://main"
