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
