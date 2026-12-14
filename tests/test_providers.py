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
    with pytest.raises(ValueError, match="providers add together"):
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


# -- custom providers --------------------------------------------------------------
def test_a_local_server_needs_no_key():
    providers.add_provider("lmstudio", "http://localhost:1234/v1/", no_key=True)
    assert providers.is_cloud("lmstudio/qwen3-8b") and providers.usable("lmstudio")
    url, headers, body = providers.route("", {"model": "lmstudio/qwen3-8b", "messages": []})
    assert url == "http://localhost:1234/v1/chat/completions"
    assert "Authorization" not in headers and body["model"] == "qwen3-8b"
    providers.check("lmstudio/qwen3-8b")  # no error


def test_custom_provider_headers_key_variable_label_and_vision(monkeypatch):
    providers.add_provider("azure", "https://me.openai.azure.com/openai/v1",
                           key_env="AZURE_OPENAI_KEY", label="Azure", vision=True,
                           headers={"api-key": "az-0000000000000000"})
    assert not providers.usable("azure")
    monkeypatch.setenv("AZURE_OPENAI_KEY", "env-az-111111111111")
    assert providers.key_for("azure") == ("env-az-111111111111", "AZURE_OPENAI_KEY")
    _url, headers, _ = providers.route("", {"model": "azure/gpt-5", "messages": []})
    assert headers["api-key"] == "az-0000000000000000"
    assert headers["Authorization"] == "Bearer env-az-111111111111"
    assert "vision" in providers.capabilities("azure/gpt-5")
    d = providers.describe("azure")
    assert d["label"] == "Azure" and d["headers"]["api-key"] != "az-0000000000000000"


def test_a_built_in_provider_can_point_elsewhere_and_back():
    providers.set_key("openai", "sk-test-1234567890abcd")
    providers.add_provider("openai", "https://gateway.example/v1")
    assert providers.route("", {"model": "openai/x", "messages": []})[0] == \
        "https://gateway.example/v1/chat/completions"
    assert providers.key_for("openai")[0] == "sk-test-1234567890abcd"  # key kept
    assert providers.remove_provider("openai")
    assert providers._url_of("openai") == "https://api.openai.com/v1"


def test_bad_provider_definitions_are_refused():
    for name, url in (("Bad Name", "https://x"), ("ok", "ftp://x"), ("a/b", "https://x")):
        with pytest.raises(ValueError):
            providers.add_provider(name, url)
    with pytest.raises(ValueError):
        providers.add_provider("ok", "https://x", headers={"bad header": "v"})


def test_keys_remove_keeps_the_provider():
    providers.add_provider("together", "https://api.together.xyz/v1", key="tk-0000000000000")
    assert providers.forget_key("together")
    assert "together" in providers.known() and not providers.usable("together")


def test_providers_commands(capsys):
    cli.main(["providers", "add", "lmstudio", "http://localhost:1234/v1", "--no-key"])
    cli.main(["providers", "add", "corp", "https://llm.corp.example/v1", "--key",
              "ck-secret-99999999999", "--header", "X-Team: tools", "--vision"])
    cli.main(["providers"])
    out = capsys.readouterr().out
    assert "lmstudio" in out and "not needed" in out and "corp" in out
    assert "ck-secret-99999999999" not in out and "X-Team" in out
    body = json.dumps({"data": [{"id": "qwen3-8b"}]}).encode()
    with mock.patch("urllib.request.urlopen", return_value=_Resp(body)):
        cli.main(["providers", "test", "lmstudio"])
    assert "works: qwen3-8b" in capsys.readouterr().out
    cli.main(["providers", "remove", "corp"])
    assert "corp" not in providers.known()


def test_providers_add_asks_for_the_key_and_enter_means_none(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    with mock.patch("getpass.getpass", return_value=""):
        cli.main(["providers", "add", "vllm", "http://gpu-box:8000/v1"])
    assert providers.usable("vllm") and not providers.needs_key("vllm")
    with mock.patch("getpass.getpass", return_value="vk-000000000000000"):
        cli.main(["providers", "add", "vllm2", "http://gpu-box:8001/v1"])
    assert providers.key_for("vllm2")[0] == "vk-000000000000000"


# -- Gemini thought signatures ----------------------------------------------------
def _calls_sse(*calls):
    events = [{"choices": [{"delta": {"tool_calls": [dict(c, index=i)]}}]}
              for i, c in enumerate(calls)]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return io.BytesIO(body.encode())


def test_gemini_signatures_go_back_with_the_calls_grouped(tmp_path):
    providers.set_key("gemini", "gm-0000000000000")
    sig = {"google": {"thought_signature": "SIG-A"}}
    replies = [_calls_sse(
        {"id": "c1", "type": "function", "extra_content": sig,
         "function": {"name": "ls", "arguments": json.dumps({"path": str(tmp_path)})}},
        {"id": "c2", "type": "function",
         "function": {"name": "ls", "arguments": json.dumps({"path": str(tmp_path)})}}),
        _sse("done")]
    sent = []

    def fake_open(url, payload, headers=None, provider=None):
        sent.append(json.loads(json.dumps(payload)))
        return replies.pop(0)

    history = [{"role": "user", "content": "list"}]
    with mock.patch.object(chat, "_open", fake_open):
        assert chat.agent_turn("h", "gemini/gemini-3-pro", history) == "done"
    msgs = sent[1]["messages"]
    roles = [m["role"] for m in msgs]
    assert roles == ["user", "assistant", "tool", "tool"]  # calls first, then results
    calls = msgs[1]["tool_calls"]
    assert [c["id"] for c in calls] == ["c1", "c2"]
    assert calls[0]["extra_content"] == sig and "extra_content" not in calls[1]


def test_calls_superserve_made_get_gemini_placeholder_and_others_stay_plain():
    providers.set_key("gemini", "gm-0000000000000")
    providers.set_key("openai", "sk-test-1234567890abcd")
    history = [{"role": "user", "content": "q"},
               {"role": "assistant", "content": None, "tool_calls": [
                   {"id": "text_questions", "type": "function",
                    "function": {"name": "ask_user", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "text_questions", "content": "a"}]
    _u, _h, body = providers.route("", {"model": "gemini/gemini-3-pro", "messages": history})
    assert body["messages"][1]["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "skip_thought_signature_validator"}}
    history[1]["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "S"}}
    _u, _h, body = providers.route("", {"model": "openai/gpt-5", "messages": history})
    assert set(body["messages"][1]["tool_calls"][0]) == {"id", "type", "function"}
    assert history[1]["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "S"}}


def test_freegate_is_built_in():
    assert not providers.usable("freegate")
    providers.set_key("freegate", "fg_live_000000000000")
    url, headers, body = providers.route("", {"model": "freegate/oss-120b", "messages": [],
                                              "max_tokens": 300})
    assert url == "https://api.firesafety.men/v1/chat/completions"
    assert headers["Authorization"] == "Bearer fg_live_000000000000"
    assert body["model"] == "oss-120b" and body["max_completion_tokens"] == 300
    assert "vision" in providers.capabilities("freegate/qwen38")
    assert "vision" not in providers.capabilities("freegate/oss-120b")


def test_requests_say_they_come_from_superserve():
    # Cloudflare (in front of FreeGate) refuses Python's default User-Agent.
    providers.set_key("freegate", "fg_live_000000000000")
    _u, headers, _b = providers.route("", {"model": "freegate/oss-20b", "messages": []})
    assert headers["User-Agent"].startswith("SuperServe/")
    providers.add_provider("lmstudio", "http://localhost:1234/v1", no_key=True)
    assert providers.headers("lmstudio")["User-Agent"].startswith("SuperServe/")
