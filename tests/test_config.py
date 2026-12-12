"""Tests for settings and saved sessions."""
import json

import pytest

from superserve import config


def test_defaults_when_unset():
    assert config.get("model") == config.DEFAULT_MODEL
    assert config.get("auto_approve") is False


def test_set_and_read_back():
    config.set_value("model", "qwen2.5-coder:7b")
    config.set_value("auto_approve", "yes")
    assert config.get("model") == "qwen2.5-coder:7b"
    assert config.get("auto_approve") is True
    assert json.loads(config.config_path().read_text())["auto_approve"] is True


def test_rejects_unknown_key_and_bad_bool():
    with pytest.raises(KeyError):
        config.set_value("colour", "blue")
    with pytest.raises(ValueError):
        config.set_value("auto_approve", "maybe")


def test_corrupt_config_falls_back_to_defaults():
    config.config_path().parent.mkdir(parents=True)
    config.config_path().write_text("{not json")
    assert config.get("model") == config.DEFAULT_MODEL


def test_session_round_trip_without_system_prompt():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello there"},
            {"role": "assistant", "content": "hi"}]
    config.save_session("s1", "m", "/proj", msgs)
    record = config.load_session("s1")
    assert record["messages"] == msgs[1:]
    assert record["title"] == "hello there"
    assert record["cwd"] == "/proj" and record["model"] == "m"


def test_empty_session_is_not_saved():
    assert config.save_session("s2", "m", "/p", [{"role": "system", "content": "x"}]) is None
    assert config.list_sessions() == []


def test_list_and_latest_by_folder():
    import time
    config.save_session("a", "m", "/one", [{"role": "user", "content": "first"}])
    time.sleep(0.01)
    config.save_session("b", "m", "/two", [{"role": "user", "content": "second"}])
    time.sleep(0.01)
    config.save_session("c", "m", "/one", [{"role": "user", "content": "third"}])
    assert [s["id"] for s in config.list_sessions()] == ["c", "b", "a"]
    assert [s["id"] for s in config.list_sessions(cwd="/one")] == ["c", "a"]
    assert config.latest_session("/one")["id"] == "c"
    assert config.latest_session("/nowhere") is None


def test_load_by_prefix_and_ambiguity():
    config.save_session("20261211-aaaa", "m", "/p", [{"role": "user", "content": "x"}])
    config.save_session("20261211-bbbb", "m", "/p", [{"role": "user", "content": "y"}])
    assert config.load_session("20261211-a")["id"] == "20261211-aaaa"
    with pytest.raises(KeyError):
        config.load_session("20261211")
    with pytest.raises(KeyError):
        config.load_session("zzz")


def test_context_length_parsing():
    assert config.get("context_length") == 16384
    assert config.set_value("context_length", "8192") == 8192
    assert config.set_value("context_length", "32k") == 32768
    assert config.set_value("context_length", "16,384") == 16384
    with pytest.raises(ValueError):
        config.set_value("context_length", "lots")
    with pytest.raises(ValueError):
        config.set_value("context_length", "512")
    assert config.get("context_length") == 16384


def test_interface_choices():
    assert config.set_value("interface", "inline") == "inline"
    with pytest.raises(ValueError):
        config.set_value("interface", "sideways")
