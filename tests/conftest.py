"""Keep tests away from the real ~/.config and ~/.local/share."""
import pytest


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path


@pytest.fixture(autouse=True)
def no_capability_lookups(request, monkeypatch):
    """Sessions ask Ollama whether a model reasons by itself; in tests, no
    (unless the test is marked real_capabilities)."""
    from superserve import chat
    if "real_capabilities" in request.keywords:
        return
    monkeypatch.setattr(chat, "reasons_natively", lambda host, model: False)


def pytest_configure(config):
    config.addinivalue_line("markers", "real_capabilities: ask the (mocked) server for real")


@pytest.fixture(autouse=True)
def no_cloud_keys(monkeypatch):
    """Keys in the real environment must not leak into tests."""
    from superserve import providers
    for _url, names, _label, _sees in providers.PROVIDERS.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_system_clipboard(monkeypatch):
    """Copying in the full-screen chat must not reach the real clipboard."""
    from superserve import tui
    monkeypatch.setattr(tui, "_system_copy", lambda text: None)


@pytest.fixture(autouse=True)
def no_model_catalogs(monkeypatch):
    """Providers' public model lists (OpenRouter, Hugging Face) aren't fetched
    in tests; a test puts in the list it wants."""
    from superserve import providers
    monkeypatch.setattr(providers, "_VISION", {"openrouter": {}, "huggingface": {}})


HEALTHY = {"total": 16 * 1024 ** 3, "available": 8 * 1024 ** 3,
           "swap_total": 8 * 1024 ** 3, "swap_free": 8 * 1024 ** 3}


@pytest.fixture(autouse=True)
def no_real_memory_guard(monkeypatch):
    """Tests never read this computer's memory, ask the real server for model
    sizes or loaded models, or end processes: a test sets what it needs."""
    from superserve import memory

    def refuse(pid, sig):
        raise AssertionError(f"a test tried to end process {pid}")
    monkeypatch.setattr(memory, "_kill", refuse)
    monkeypatch.setattr(memory, "meminfo", lambda: dict(HEALTHY))
    monkeypatch.setattr(memory, "model_size", lambda host, model: None)
    monkeypatch.setattr(memory, "loaded", lambda host: [])
    monkeypatch.setattr(memory, "runners", lambda: [])
    monkeypatch.setattr(memory, "room", lambda: (16 * 1024 ** 3, None))
    monkeypatch.setattr(memory, "_unload", lambda host, model, timeout=5: False)
    from superserve import chat
    monkeypatch.setattr(chat, "_warned_big", set())


@pytest.fixture(autouse=True)
def no_real_clipboard_reads(monkeypatch):
    """Reading the clipboard (wl-paste, xclip, osascript, pbpaste) never
    reaches the real one: by default it looks empty. A test fakes it."""
    from superserve import references
    monkeypatch.setattr(references, "_run", lambda cmd, timeout=10: (1, b"", "empty in tests"))


@pytest.fixture(autouse=True)
def models_already_loaded(monkeypatch):
    """Tests don't ask the real server whether a model is in memory: it is,
    unless a test says otherwise."""
    from superserve import chat
    monkeypatch.setattr(chat, "_cold", lambda host, model: False)
