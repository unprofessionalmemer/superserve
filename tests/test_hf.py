"""Hugging Face: local GGUF models through Ollama, and the cloud provider."""
import io
import json
from types import SimpleNamespace
from unittest import mock

import pytest

from superserve import cli, hf, providers

GB = hf.GB

SIBLINGS = [
    {"rfilename": "README.md", "size": 5000},
    {"rfilename": "model-q2_k.gguf", "size": int(3.0 * GB)},
    {"rfilename": "model-q4_k_m.gguf", "size": int(4.7 * GB)},
    {"rfilename": "model-q6_k.gguf", "size": int(5.8 * GB)},
    {"rfilename": "model-q8_0.gguf", "size": int(7.5 * GB)},
    {"rfilename": "model-fp16-00001-of-00002.gguf", "size": int(8 * GB)},   # split: skipped
    {"rfilename": "mmproj-model-f16.gguf", "size": int(0.6 * GB)},          # vision part
]

DETAILS = {"id": "Qwen/Coder-GGUF", "siblings": SIBLINGS, "downloads": 9, "likes": 1,
           "gguf": {"total": 7_600_000_000, "context_length": 131072,
                    "chat_template": "{% if tools %}...{% endif %}"}}


# -- names ---------------------------------------------------------------------
@pytest.mark.parametrize("name,expected", [
    ("hf.co/Qwen/Coder-GGUF", ("Qwen/Coder-GGUF", None)),
    ("hf.co/Qwen/Coder-GGUF:q4_k_m", ("Qwen/Coder-GGUF", "Q4_K_M")),
    ("huggingface.co/Qwen/Coder-GGUF", ("Qwen/Coder-GGUF", None)),
    ("https://huggingface.co/Qwen/Coder-GGUF/tree/main", ("Qwen/Coder-GGUF", None)),
    ("https://huggingface.co/Qwen/Coder-GGUF?x=1", ("Qwen/Coder-GGUF", None)),
    ("ornith:9b", None),
    ("hf.co/justone", None),
    ("openai/gpt-5", None),
])
def test_names(name, expected):
    assert hf.parse(name) == expected


def test_hf_co_models_stay_local_and_huggingface_ones_are_cloud():
    assert not providers.is_cloud("hf.co/Qwen/Coder-GGUF:Q4_K_M")
    assert providers.split("huggingface/Qwen/Qwen3-Coder:fastest") == \
        ("huggingface", "Qwen/Qwen3-Coder:fastest")
    assert providers.split("hf/Qwen/Qwen3-Coder")[0] == "huggingface"


# -- quantizations and what fits --------------------------------------------------
def test_quants_are_the_single_file_ggufs_smallest_first():
    assert [q for q, _, _ in hf.quants(SIBLINGS)] == ["Q2_K", "Q4_K_M", "Q6_K", "Q8_0"]


def test_the_best_that_fits_with_room_for_the_context_window():
    files = hf.quants(SIBLINGS)
    assert hf.choose(files, 8 * GB)[:2] == ("Q6_K", int(5.8 * GB))   # Q8_0 leaves no room
    assert hf.choose(files, 12 * GB)[0] == "Q8_0"
    assert hf.choose(files, 8 * GB)[2] is True
    assert hf.choose(files, 2 * GB) == ("Q2_K", int(3.0 * GB), False)  # nothing fits
    assert hf.choose(files, None)[0] == "Q4_K_M"                       # no GPU found
    assert hf.choose([], 8 * GB) is None


def _hub(responses):
    """Fake Hugging Face answering by URL piece."""
    def fake(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        for piece, body in responses.items():
            if piece in url:
                return io.BytesIO(json.dumps(body).encode())
        raise AssertionError(f"unexpected request {url}")
    return fake


def test_details_say_whether_the_template_has_tools():
    with mock.patch.object(hf.urllib.request, "urlopen", _hub({"/api/models/": DETAILS})):
        info = hf.details("Qwen/Coder-GGUF")
    assert info["tools"] is True and info["context_length"] == 131072
    no_tools = dict(DETAILS, gguf={"chat_template": "{{ messages }}"})
    with mock.patch.object(hf.urllib.request, "urlopen", _hub({"/api/models/": no_tools})):
        assert hf.details("x/y")["tools"] is False


def test_search_asks_for_gguf_models_by_downloads():
    seen = []

    def fake(req, timeout=None):
        seen.append(req.full_url)
        return io.BytesIO(json.dumps([{"id": "a/b-GGUF", "downloads": 5}]).encode())
    with mock.patch.object(hf.urllib.request, "urlopen", fake):
        assert hf.search("qwen coder") == [{"id": "a/b-GGUF", "downloads": 5, "likes": 0}]
    assert "filter=gguf" in seen[0] and "sort=downloads" in seen[0] and "qwen+coder" in seen[0]


def test_hub_errors_are_plain():
    import urllib.error

    def fake(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "nope", {}, None)
    with mock.patch.object(hf.urllib.request, "urlopen", fake):
        with pytest.raises(hf.HFError, match="no such model"):
            hf.details("x/y")


# -- the commands -------------------------------------------------------------------
def test_pull_picks_the_quantization_that_fits(capsys):
    ran = []
    with mock.patch.object(hf.urllib.request, "urlopen", _hub({"/api/models/": DETAILS})), \
            mock.patch.object(hf, "vram_bytes", lambda: 8 * GB), \
            mock.patch.object(cli, "ensure_server", lambda: None), \
            mock.patch.object(cli, "_run", lambda cmd, check=False: ran.append(cmd)
                              or SimpleNamespace(returncode=0)):
        with pytest.raises(SystemExit) as done:
            cli.cmd_models_pull(SimpleNamespace(name="https://huggingface.co/Qwen/Coder-GGUF"))
    assert done.value.code == 0
    assert ran == [["ollama", "pull", "hf.co/Qwen/Coder-GGUF:Q6_K"]]
    out = capsys.readouterr().out
    assert "Q6_K" in out and "fits your 8.0 GB GPU" in out


def test_pull_keeps_a_chosen_quantization_and_plain_ollama_names():
    ran = []
    with mock.patch.object(cli, "ensure_server", lambda: None), \
            mock.patch.object(cli, "_run", lambda cmd, check=False: ran.append(cmd)
                              or SimpleNamespace(returncode=0)):
        for name in ("hf.co/Qwen/Coder-GGUF:q8_0", "ornith:9b"):
            with pytest.raises(SystemExit):
                cli.cmd_models_pull(SimpleNamespace(name=name))
    assert ran == [["ollama", "pull", "hf.co/Qwen/Coder-GGUF:Q8_0"],
                   ["ollama", "pull", "ornith:9b"]]


def test_pull_refuses_a_repo_without_a_gguf():
    no_gguf = dict(DETAILS, siblings=[{"rfilename": "model.safetensors", "size": 1}])
    with mock.patch.object(hf.urllib.request, "urlopen", _hub({"/api/models/": no_gguf})), \
            mock.patch.object(cli, "ensure_server", lambda: None):
        with pytest.raises(SystemExit, match="no GGUF file"):
            cli.cmd_models_pull(SimpleNamespace(name="hf.co/org/plain-model"))


def test_search_shows_the_pick_for_this_gpu(capsys):
    hub = _hub({"/api/models?": [{"id": "Qwen/Coder-GGUF", "downloads": 1234}],
                "/api/models/": DETAILS})
    with mock.patch.object(hf.urllib.request, "urlopen", hub), \
            mock.patch.object(hf, "vram_bytes", lambda: 8 * GB):
        cli.cmd_models_search(SimpleNamespace(query=["qwen", "coder"], limit=5))
    out = capsys.readouterr().out
    assert "hf.co/Qwen/Coder-GGUF" in out and "Q6_K" in out and "1,234" in out


def test_search_is_parsed():
    parser = cli.build_parser() if hasattr(cli, "build_parser") else None
    if parser is None:
        pytest.skip("no parser builder")
    args = parser.parse_args(["models", "search", "qwen", "coder", "--limit", "3"])
    assert args.query == ["qwen", "coder"] and args.limit == 3


# -- the cloud provider ----------------------------------------------------------------
def test_huggingface_cloud_models_need_a_token(monkeypatch, isolated_dirs):
    assert not providers.usable("huggingface")
    assert "HF_TOKEN" in providers.missing_key_message("huggingface/Qwen/Qwen3-Coder")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    assert providers.usable("huggingface")
    url, headers, payload = providers.route(
        "http://localhost:11434/v1/chat/completions",
        {"model": "huggingface/Qwen/Qwen3-Coder:fastest", "messages": []})
    assert url == "https://router.huggingface.co/v1/chat/completions"
    assert payload["model"] == "Qwen/Qwen3-Coder:fastest"
    assert headers["Authorization"] == "Bearer hf_test"


def test_huggingface_capabilities_come_from_its_model_list(monkeypatch):
    monkeypatch.setitem(providers._VISION, "huggingface", {
        "org/sees": {"vision": True, "tools": True},
        "org/no-tools": {"vision": False, "tools": False}})
    assert providers.capabilities("huggingface/org/sees:together") == \
        ["completion", "tools", "thinking", "vision"]
    assert "tools" not in providers.capabilities("huggingface/org/no-tools")
    assert "tools" in providers.capabilities("huggingface/org/unknown")
