"""Tests for keeping a local model from swamping the computer."""
import itertools
import json
import signal
import subprocess
import time
from unittest import mock

import pytest

from superserve import chat, cli, memory
from conftest import HEALTHY

GB = 1024 ** 3
LOCAL = "http://127.0.0.1:11434"
SWAMPED = {"total": 14 * GB, "available": int(1.5 * GB), "swap_total": 22 * GB,
           "swap_free": 0}


# ---- reading memory ----

@pytest.mark.parametrize("info, bad", [
    (HEALTHY, False),
    (SWAMPED, True),
    ({"total": 16 * GB, "available": GB // 2, "swap_total": 0, "swap_free": 0}, True),
    ({"total": 16 * GB, "available": 2 * GB, "swap_total": 8 * GB, "swap_free": 6 * GB}, False),
    (None, False),
])
def test_critical(info, bad):
    assert memory.critical(info) is bad


def test_meminfo_reads_proc(tmp_path, monkeypatch):
    text = ("MemTotal:       16000000 kB\nMemFree:  100 kB\nMemAvailable:    4000000 kB\n"
            "SwapTotal:       8000000 kB\nSwapFree:        2000000 kB\n")
    real_open = open
    monkeypatch.setattr("builtins.open", lambda p, *a, **k: real_open(tmp_path / "m", *a, **k)
                        if p == "/proc/meminfo" else real_open(p, *a, **k))
    (tmp_path / "m").write_text(text)
    from importlib import reload
    fresh = reload(memory)
    try:
        assert fresh.meminfo() == {"total": 16000000 * 1024, "available": 4000000 * 1024,
                                   "swap_total": 8000000 * 1024, "swap_free": 2000000 * 1024}
    finally:
        reload(memory)


def test_is_local():
    assert memory.is_local(LOCAL) and memory.is_local("http://localhost:11436")
    assert not memory.is_local("http://h") and not memory.is_local("https://api.x.ai/v1")


# ---- does it fit ----

def _room(monkeypatch, size, ram=14 * GB, vram=8 * GB):
    monkeypatch.setattr(memory, "model_size", lambda host, model: size)
    monkeypatch.setattr(memory, "room", lambda: (ram, vram))


def test_a_model_bigger_than_memory_is_too_big(monkeypatch):
    _room(monkeypatch, int(50.6 * GB))
    warning = memory.too_big(LOCAL, "BetterGLM:latest")
    assert "50.6 GB" in warning and "22.0 GB together" in warning and "/model" in warning


def test_models_that_fit_and_remote_servers_are_fine(monkeypatch):
    _room(monkeypatch, int(5.2 * GB))
    assert memory.too_big(LOCAL, "ornith:9b") is None
    _room(monkeypatch, 60 * GB)
    assert memory.too_big("http://other-box:11434", "big") is None
    _room(monkeypatch, None)
    assert memory.too_big(LOCAL, "unknown") is None


# ---- force stop ----

PS = """\
  100     1  1000 /home/u/.SuperServe/.ollama/bin/ollama serve
  200   100  1000 /home/u/.SuperServe/.ollama/lib/ollama/llama-server --model /x --port 4
  300   100   960 /usr/bin/ollama runner --model /y
  400     1  1000 /usr/bin/llama-server --model mine-not-ollamas
  500   100  1000 /bin/sh -c something
"""


def test_runners_are_only_the_model_servers_children(monkeypatch):
    from importlib import reload
    fresh = reload(memory)  # the real runners(), not the conftest stand-in
    try:
        with mock.patch.object(fresh.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, PS, "")):
            assert sorted(fresh.runners()) == [(200, 1000), (300, 960)]
    finally:
        reload(memory)


def test_force_stop_ends_runners_and_unloads(monkeypatch):
    killed, unloaded = [], []
    monkeypatch.setattr(memory, "runners", lambda: [(200, 1000), (300, 0)])

    def kill(pid, sig):
        if pid == 300:
            raise PermissionError
        killed.append((pid, sig))
    monkeypatch.setattr(memory, "_kill", kill)
    monkeypatch.setattr(memory, "loaded", lambda host: ["BetterGLM:latest"])
    monkeypatch.setattr(memory, "_unload", lambda h, m, timeout=5: unloaded.append(m) or True)
    monkeypatch.setattr(memory.time, "sleep", lambda s: None)
    report = memory.force_stop(LOCAL)
    assert killed == [(200, signal.SIGKILL)] and unloaded == ["BetterGLM:latest"]
    assert report == {"killed": [200], "unloaded": ["BetterGLM:latest"], "refused": [300]}
    line = memory.describe(report)
    assert "BetterGLM:latest unloaded" in line and "systemctl restart ollama" in line


def test_force_stop_never_ends_processes_for_a_remote_server(monkeypatch):
    monkeypatch.setattr(memory, "runners", lambda: [(200, 1000)])
    assert memory.force_stop("http://other-box:11434")["killed"] == []
    monkeypatch.setattr(memory, "runners", lambda: [])
    assert memory.describe(memory.force_stop(LOCAL)) == "force-stopped: no model was loaded"


# ---- the watchdog ----

def _watch(readings, interval=0.005):
    feed = iter(readings)
    last = [None]

    def read():
        last[0] = next(feed, last[0])
        return last[0]
    fired = []
    dog = memory.Watchdog(lambda: fired.append(1), read=read)
    dog.INTERVAL = interval
    dog.start()
    time.sleep(0.2)
    dog.stop()
    return dog.fired, fired


def test_watchdog_fires_once_memory_runs_out():
    assert _watch([HEALTHY, HEALTHY, SWAMPED]) == (True, [1])


def test_watchdog_ignores_a_single_bad_reading():
    assert _watch([HEALTHY, SWAMPED, HEALTHY]) == (False, [])


def test_watchdog_on_a_busy_computer_waits_for_it_to_get_worse():
    worse = dict(SWAMPED, available=SWAMPED["available"] // 3)
    assert _watch([SWAMPED, SWAMPED]) == (False, [])
    assert _watch([SWAMPED, SWAMPED, worse]) == (True, [1])


# ---- in the agent ----

class Endless:
    def __init__(self):
        self.closed = False

    def __enter__(self): return self
    def __exit__(self, *a): self.closed = True

    def __iter__(self):
        for i in itertools.count():
            assert i < 5000, "never stopped"
            time.sleep(0.002)
            yield f"data: {json.dumps({'choices': [{'delta': {'content': f'w{i} '}}]})}\n".encode()


def _reply(text):
    import io
    body = f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\ndata: [DONE]\n\n"
    return io.BytesIO(body.encode())


def test_too_big_model_is_refused_once_then_allowed(monkeypatch):
    _room(monkeypatch, 60 * GB)
    history = [{"role": "user", "content": "hi"}]
    with mock.patch.object(chat, "_open", lambda url, payload: _reply("Hello.")):
        with pytest.raises(RuntimeError, match="too big|60.0 GB"):
            chat.agent_turn(LOCAL, "BetterGLM", history)
        assert chat.agent_turn(LOCAL, "BetterGLM", history) == "Hello."


def test_running_out_of_memory_force_stops_the_model(monkeypatch):
    readings = iter([HEALTHY] + [SWAMPED] * 10_000)
    monkeypatch.setattr(memory, "meminfo", lambda: next(readings))
    monkeypatch.setattr(memory.Watchdog, "INTERVAL", 0.01)
    stopped = []
    monkeypatch.setattr(memory, "force_stop", lambda host: stopped.append(host))
    stream = Endless()
    with mock.patch.object(chat, "_open", lambda url, payload: stream):
        with pytest.raises(RuntimeError, match="running out of memory"):
            chat.agent_turn(LOCAL, "BetterGLM", [{"role": "user", "content": "hi"}])
    assert stopped == [LOCAL] and stream.closed


def test_ctrl_c_is_still_ctrl_c(monkeypatch):
    def boom(url, payload):
        raise KeyboardInterrupt
    with mock.patch.object(chat, "_open", boom):
        with pytest.raises(KeyboardInterrupt):
            chat.agent_turn(LOCAL, "m", [{"role": "user", "content": "hi"}])


def test_forcestop_slash_command(monkeypatch):
    monkeypatch.setattr(memory, "force_stop", lambda host: {
        "killed": [1], "unloaded": ["m"], "refused": []})
    said = []
    chat._handle_slash("/forcestop", chat.ChatSession("m", LOCAL), say=said.append)
    assert said == ["force-stopped: m unloaded, its memory is free again"]


def test_force_stop_command(monkeypatch, capsys):
    monkeypatch.setattr(memory, "force_stop", lambda host: {
        "killed": [], "unloaded": [], "refused": []})
    cli.main(["force-stop"])
    cli.main(["unload"])
    assert capsys.readouterr().out.count("no model was loaded") == 2


# ---- the full-screen chat ----

import threading  # noqa: E402

from test_tui import _run, _send, _texts, _until  # noqa: E402


class Stuck:
    """A model that's loading and won't answer until its runner is ended."""
    def __init__(self):
        self.freed = threading.Event()

    def __enter__(self): return self
    def __exit__(self, *a): return False

    def __iter__(self):
        assert self.freed.wait(10), "never force-stopped"
        raise OSError("connection reset: the runner was ended")
        yield  # noqa


def _forced(monkeypatch, stream):
    calls = []

    def force_stop(host):
        calls.append(host)
        stream.freed.set()
        return {"killed": [1], "unloaded": ["test-model"], "refused": []}
    monkeypatch.setattr(memory, "force_stop", force_stop)
    return calls


async def _stopped(pilot, app, calls):
    await _until(pilot, lambda: not app.running and calls)
    await _until(pilot, lambda: "force-stopped: test-model unloaded" in _texts(app))
    assert [m["role"] for m in app.session.history] == ["system"]


@pytest.mark.parametrize("keys", [["ctrl+k"], ["escape", "escape"]])
def test_keys_force_stop_a_stuck_model(monkeypatch, keys):
    stream = Stuck()
    calls = _forced(monkeypatch, stream)

    async def t(pilot, app):
        await _send(pilot, app, "hi")
        await _until(pilot, lambda: app.running)
        for key in keys:
            await pilot.pause(0.1)
            await pilot.press(key)
        await _stopped(pilot, app, calls)
    _run([stream], t)


def test_force_stop_button(monkeypatch):
    stream = Stuck()
    calls = _forced(monkeypatch, stream)

    async def t(pilot, app):
        await _send(pilot, app, "hi")
        await _until(pilot, lambda: "force stop" in str(app.query_one("#force").content))
        await pilot.click("#force")
        await _stopped(pilot, app, calls)
        await pilot.pause(0.3)
        assert str(app.query_one("#force").content) == ""
    _run([stream], t)


def test_forcestop_typed_while_answering(monkeypatch):
    stream = Stuck()
    calls = _forced(monkeypatch, stream)

    async def t(pilot, app):
        await _send(pilot, app, "hi")
        await _until(pilot, lambda: app.running)
        await _send(pilot, app, "/forcestop")
        await _stopped(pilot, app, calls)
    _run([stream], t)


def test_models_list_marks_models_too_big_for_this_computer(monkeypatch, capsys):
    monkeypatch.setattr(cli, "ensure_server", lambda: None)
    monkeypatch.setattr(cli, "ollama_models_dir", lambda: None)
    monkeypatch.setattr(cli, "model_details", lambda: [
        {"name": "BetterGLM:latest", "size": int(50.6 * GB), "params": "269B", "tools": True},
        {"name": "ornith:9b", "size": int(5.2 * GB), "params": "9.0B", "tools": True}])
    monkeypatch.setattr(memory, "room", lambda: (14 * GB, 8 * GB))
    cli.cmd_models(None)
    lines = capsys.readouterr().out.splitlines()
    assert "⚠" in next(l for l in lines if "BetterGLM" in l)
    assert "⚠" not in next(l for l in lines if "ornith" in l)
    assert "too big" in " ".join(lines) and "14.0 GB + 8.0 GB GPU" in " ".join(lines)
