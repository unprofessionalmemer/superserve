"""Tests for accelerated generation: agents, workflows, the accelgen tool, the
model swap and the profile switch. No model server is needed: chat._open is
replaced by fakes that answer like Ollama."""
import contextlib
import io
import json
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from superserve import accel, chat, config


def _sse(text):
    body = (f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\n"
            "data: [DONE]\n\n")
    return io.BytesIO(body.encode())


def _tool_sse(name, args):
    event = {"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}
    return io.BytesIO(f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())


@contextlib.contextmanager
def no_servers(log=None):
    """Replace the helper server and model swap with a stand-in."""
    class FakeHelpers:
        def __init__(self, prof, main_host, models, report=None, swap=True):
            self.host = "http://helpers"
            if log is not None:
                log.append(("helpers", prof["parallel"], tuple(models)))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    with mock.patch.object(accel, "Helpers", FakeHelpers):
        yield


def _session(profile="accelerated", tmp_path=None, confirm=None):
    s = chat.ChatSession("main-model", "http://main", confirm=confirm or (lambda n, a: True),
                         cwd=str(tmp_path) if tmp_path else None, profile=profile)
    return s


def _task_of(payload):
    return next(m["content"] for m in payload["messages"] if m["role"] == "user")


def _system_of(payload):
    return payload["messages"][0]["content"]


# ---- agents ----

AGENT_MD = """---
name: tester
description: writes tests
tools: read, grep, write
model: qwen2.5-coder:7b
profiles: [turbo]
---
You write tests.
"""


def test_parse_agent_file():
    a = accel.parse_agent_file(AGENT_MD, "user")
    assert (a.name, a.description, a.model) == ("tester", "writes tests", "qwen2.5-coder:7b")
    assert a.tool_names() == ["read", "bash", "write"]   # grep is done with bash here
    assert a.profiles == ("turbo",) and a.prompt == "You write tests."
    assert a.available_in("turbo") and not a.available_in("accelerated")
    assert not a.available_in("regular")
    assert accel.parse_agent_file("no front matter") is None
    assert accel.parse_agent_file("---\nname: x\n---\nbody") is None  # needs a description


def test_user_agents_override_and_project_agents_need_opting_in(tmp_path):
    user = accel.user_agents_dir()
    user.mkdir(parents=True)
    (user / "worker.md").write_text("---\nname: worker\ndescription: my worker\n---\nMine.")
    proj = tmp_path / ".superserve" / "agents"
    proj.mkdir(parents=True)
    (proj / "local.md").write_text("---\nname: local\ndescription: project agent\n---\nHi.")
    names = {a.name: a for a in accel.discover_agents(tmp_path)}
    assert names["worker"].description == "my worker" and names["worker"].source == "user"
    assert "local" not in names
    (tmp_path / "sub").mkdir()                       # found from a subfolder too
    names = {a.name: a for a in accel.discover_agents(tmp_path / "sub", include_project=True)}
    assert names["local"].source == "project"


def test_parse_plan():
    assert accel.parse_plan('Here:\n```json\n["a", "b"]\n```') == ["a", "b"]
    assert accel.parse_plan('[{"task": "x"}, "y", ""]') == ["x", "y"]
    assert accel.parse_plan("no list here") == []
    assert len(accel.parse_plan(json.dumps([str(i) for i in range(10)]))) == 6


# ---- offering the tool ----

def test_tool_only_offered_when_a_profile_is_on(tmp_path):
    assert _session("regular", tmp_path).delegate is None
    s = _session("accelerated", tmp_path)
    d = s.delegate.definition()["function"]
    assert d["name"] == "accelgen"
    assert "2 at a time" in d["description"] and "reviewer" in d["description"]
    assert "Accelerated generation is on" in s.history[0]["content"]
    s.set_profile("regular")
    assert "Accelerated generation" not in s.history[0]["content"]


def test_profile_is_saved_with_the_chat(tmp_path):
    s = _session("turbo", tmp_path)
    s.history.append({"role": "user", "content": "hi"})
    s.save()
    record = config.load_session(s.id)
    assert record["accel"] == "turbo"
    other = _session("regular", tmp_path)
    other.load(record)
    assert other.profile == "turbo" and "4 at a time" in other.history[0]["content"]


def test_default_profile_comes_from_settings(tmp_path):
    config.set_value("accel", "accelerated")
    assert chat.ChatSession("m", cwd=str(tmp_path)).profile == "accelerated"


def test_accel_slash_command(tmp_path):
    s = _session("regular", tmp_path)
    said = []
    chat._handle_slash("/accel turbo", s, say=said.append)
    assert s.profile == "turbo" and "turbo" in said[0]
    said.clear()
    chat._handle_slash("/accel", s, say=said.append)
    text = "\n".join(map(str, said))
    assert "profile: turbo" in text and "sprinter" in text
    said.clear()
    chat._handle_slash("/accel workflows", s, say=said.append)
    assert "triage" in "\n".join(map(str, said))  # turbo's recon agent
    chat._handle_slash("/accel nonsense", s, say=said.append)
    assert "unknown option" in str(said[-1])


# ---- argument checking ----

@pytest.mark.parametrize("args, message", [
    ({}, "exactly one"),
    ({"task": "a", "goal": "b"}, "exactly one"),
    ({"task": "a", "agent": "nobody"}, "unknown agent"),
    ({"tasks": []}, "exactly one"),
    ({"tasks": [{"nope": 1}]}, "at least one task"),
    ({"workflow": {"name": "feature"}}, "needs an input"),
    ({"workflow": {"name": "launch"}}, "unknown workflow"),
])
def test_bad_calls_are_explained(tmp_path, args, message):
    ok, out = accel.run_tool(args, _session(tmp_path=tmp_path))
    assert not ok and message in out


def test_off_in_regular(tmp_path):
    ok, out = accel.run_tool({"task": "x"}, _session("regular", tmp_path))
    assert not ok and "helpers are off" in out


def test_profile_gated_agent(tmp_path):
    user = accel.user_agents_dir()
    user.mkdir(parents=True)
    (user / "t.md").write_text(AGENT_MD)
    ok, out = accel.run_tool({"task": "x", "agent": "tester"}, _session("accelerated", tmp_path))
    assert not ok and "isn't available in the accelerated profile" in out


# ---- running helpers ----

class Counter:
    def __init__(self):
        self.now = self.peak = 0
        self.lock = threading.Lock()

    def __enter__(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def __exit__(self, *exc):
        with self.lock:
            self.now -= 1


def test_tasks_run_in_parallel_up_to_the_profile_limit(tmp_path):
    counter, seen = Counter(), []

    def fake_open(url, payload):
        assert url == "http://helpers/v1/chat/completions"
        assert payload["model"] == "mimo-v2.6"
        with counter:
            time.sleep(0.15)
        seen.append(_task_of(payload))
        return _sse(f"result of {_task_of(payload)}")

    log = []
    with no_servers(log), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"tasks": [{"task": f"t{i}"} for i in range(5)]},
                                 _session("accelerated", tmp_path))
    assert ok and counter.peak == 2          # accelerated: 2 at a time
    assert sorted(set(seen)) == [f"Task: t{i}" for i in range(5)]
    assert "Helpers finished 5 of 5" in out and "result of Task: t4" in out
    assert log == [("helpers", 2, ("mimo-v2.6",))]


def test_turbo_runs_four_at_a_time(tmp_path):
    counter = Counter()

    def fake_open(url, payload):
        with counter:
            time.sleep(0.15)
        return _sse("ok")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        accel.run_tool({"tasks": ["a", "b", "c", "d", "e"]}, _session("turbo", tmp_path))
    assert counter.peak == 4


def test_helpers_get_their_agent_prompt_and_tools(tmp_path):
    payloads = []

    def fake_open(url, payload):
        payloads.append(payload)
        return _sse("done")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        accel.run_tool({"task": "look around", "agent": "scout"}, _session(tmp_path=tmp_path))
    p = payloads[0]
    assert "Your role: scout" in _system_of(p) and str(tmp_path) in _system_of(p)
    assert sorted(t["function"]["name"] for t in p["tools"]) == ["bash", "ls", "read"]


def test_helper_cant_use_tools_it_wasnt_given(tmp_path):
    replies = [_tool_sse("write", {"path": "x.txt", "content": "hi"}), _sse("ok")]
    with no_servers(), mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        ok, out = accel.run_tool({"task": "t", "agent": "reviewer"}, _session(tmp_path=tmp_path))
    assert ok and not (tmp_path / "x.txt").exists()


def test_chain_passes_the_previous_result_on(tmp_path):
    tasks = []

    def fake_open(url, payload):
        tasks.append(_task_of(payload))
        return _sse(f"answer{len(tasks)}")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"chain": [{"task": "find it", "agent": "scout"},
                                            {"task": "fix it using: {previous}",
                                             "agent": "reviewer"}]},
                                 _session(tmp_path=tmp_path))
    assert ok and tasks == ["Task: find it", "Task: fix it using: answer1"]


def test_goal_is_split_then_run_in_parallel(tmp_path):
    def fake_open(url, payload):
        if _system_of(payload) == accel.SPLITTER.prompt:
            assert "tools" not in payload
            return _sse('["write docs", "write tests", "fix lint"]')
        return _sse("did " + _task_of(payload))
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"goal": "tidy the project"}, _session(tmp_path=tmp_path))
    assert ok and "3 of 3" in out and "did Task: fix lint" in out


def test_goal_that_cant_be_split_runs_as_one_task(tmp_path):
    def fake_open(url, payload):
        if _system_of(payload) == accel.SPLITTER.prompt:
            return _sse("I can't split that.")
        return _sse("did it")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"goal": "one thing"}, _session(tmp_path=tmp_path))
    assert ok and "1 of 1" in out


def test_feature_workflow_uses_the_profile_agents(tmp_path):
    calls = []

    def fake_open(url, payload):
        system = _system_of(payload)
        agent = next(a.name for a in accel.BUILTIN_AGENTS if a.prompt in system)
        calls.append((agent, _task_of(payload)))
        return _sse(f"{agent} output")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"workflow": {"name": "feature", "input": "add paging"}},
                                 _session("accelerated", tmp_path))
    agents = [a for a, _ in calls]
    assert ok and sorted(agents[:2]) == ["scout", "scout"]
    # the worker made no change, so it was nudged once
    assert agents[2:] == ["architect", "worker", "worker", "reviewer"]
    assert "scout output" in calls[2][1]          # recon handed to the plan phase
    assert "Recon: ok → Plan: ok → Implement: ok → Review: ok" in out

    calls.clear()
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        accel.run_tool({"workflow": {"name": "feature", "input": "x"}}, _session("turbo", tmp_path))
    assert [a for a, _ in calls] == ["triage", "triage", "architect", "sprinter", "sprinter",
                                     "reviewer"]


def test_failed_phase_stops_a_workflow(tmp_path):
    def fake_open(url, payload):
        raise RuntimeError("model crashed")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"workflow": {"name": "debug", "input": "500 error"}},
                                 _session(tmp_path=tmp_path))
    assert not ok and "stopped early" in out and "Reproduce: failed" in out
    assert "failed: model crashed" in out


def test_helper_approvals_name_the_helper_and_come_one_at_a_time(tmp_path):
    asked, active = [], Counter()

    def confirm(name, args):
        with active:
            asked.append(chat.requester())
            time.sleep(0.05)
        return False
    replies = {}

    def fake_open(url, payload):
        task = _task_of(payload)
        n = replies.get(task, 0)
        replies[task] = n + 1
        if n == 0:
            return _tool_sse("bash", {"command": "rm -rf build"})
        return _sse("declined, ok")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        accel.run_tool({"tasks": ["a", "b"]}, _session(tmp_path=tmp_path, confirm=confirm))
    assert sorted(asked) == ["helper 1 (worker)", "helper 2 (worker)"]
    assert active.peak == 1
    assert chat.requester() is None


def test_stopping_stops_the_helpers(tmp_path):
    cancel = chat.Cancel()

    def fake_open(url, payload):
        cancel.trigger()       # the user presses Esc while helpers run
        return _sse("late")
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        with pytest.raises(KeyboardInterrupt):
            accel.run_tool({"tasks": ["a", "b"]}, _session(tmp_path=tmp_path), cancel=cancel)


def test_progress_is_reported(tmp_path):
    events = []

    class Out:
        def subagent(self, kind, data):
            events.append(kind)
    with no_servers(), mock.patch.object(chat, "_open", lambda u, p: _sse("ok")):
        accel.run_tool({"tasks": ["a", "b"]}, _session(tmp_path=tmp_path), out=Out())
    assert events.count("start") == 2 and events.count("done") == 2


def test_agent_turn_runs_accelgen_through_the_session(tmp_path):
    s = _session(tmp_path=tmp_path)
    main_replies = [_tool_sse("accelgen", {"task": "count files"}), _sse("They counted 3.")]

    def fake_open(url, payload):
        if url.startswith("http://helpers"):
            return _sse("3 files")
        assert "accelgen" in [t["function"]["name"] for t in payload["tools"]]
        return main_replies.pop(0)
    s.history.append({"role": "user", "content": "how many files?"})
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        reply = chat.agent_turn(s.host, s.model, s.history, s.confirm, delegate=s.delegate)
    assert reply == "They counted 3."
    tool_msg = [m for m in s.history if m["role"] == "tool"][0]["content"]
    assert "3 files" in tool_msg


def test_accelgen_call_without_helpers_on_is_refused(tmp_path):
    s = _session("regular", tmp_path)
    replies = [_tool_sse("accelgen", {"task": "x"}), _sse("ok")]
    s.history.append({"role": "user", "content": "go"})
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        chat.agent_turn(s.host, s.model, s.history, s.confirm, delegate=s.delegate)
    tool_msg = [m for m in s.history if m["role"] == "tool"][0]["content"]
    assert "isn't available" in tool_msg


# ---- the model swap ----

def test_helpers_swap_models_around_the_work(monkeypatch):
    calls = []
    monkeypatch.setattr(accel, "loaded_models",
                        lambda host: ["main:14b"] if host == "http://main" else ["helper:7b"])
    monkeypatch.setattr(accel, "unload", lambda host, model: calls.append(("unload", host, model)))
    monkeypatch.setattr(accel, "ensure_helper_server",
                        lambda prof: calls.append(("start", prof["parallel"])) or "http://h")
    with accel.Helpers(accel.profile("accelerated"), "http://main", ["helper:7b"]) as h:
        calls.append(("work", h.host))
    assert calls == [("unload", "http://main", "main:14b"), ("start", 2), ("work", "http://h"),
                     ("unload", "http://h", "helper:7b")]


def test_helper_server_restarts_when_the_profile_changes(monkeypatch, tmp_path):
    started = []

    class FakeProc:
        pid = 4242
        def poll(self): return None
    monkeypatch.setattr(accel, "server_up", lambda host: bool(started) or state_written[0])
    state_written = [False]
    monkeypatch.setattr(accel.subprocess, "Popen",
                        lambda cmd, **kw: started.append(kw["env"]) or FakeProc())
    stopped = []
    monkeypatch.setattr(accel, "stop_helper_server", lambda: stopped.append(1))
    accel.ensure_helper_server(accel.profile("accelerated"))
    env = started[0]
    assert env["OLLAMA_NUM_PARALLEL"] == "2" and env["OLLAMA_CONTEXT_LENGTH"] == "8192"
    assert env["OLLAMA_HOST"] == "127.0.0.1:11436"
    accel.ensure_helper_server(accel.profile("accelerated"))   # same settings: reused
    assert len(started) == 1 and not stopped
    accel.ensure_helper_server(accel.profile("turbo"))
    assert stopped and started[-1]["OLLAMA_NUM_PARALLEL"] == "4"


def test_stop_only_stops_our_own_server(monkeypatch):
    accel._state_path().parent.mkdir(parents=True, exist_ok=True)
    accel._state_path().write_text(json.dumps({"pid": 1, "parallel": 2, "context": 8192}))
    killed = []
    monkeypatch.setattr(accel.os, "kill", lambda pid, sig: killed.append(pid))
    monkeypatch.setattr(accel, "_pid_is_ollama", lambda pid: False)  # pid 1 isn't ollama
    assert accel.stop_helper_server() is False and killed == []
    assert not accel._state_path().exists()


# ---- the border effect ----

def test_border_effect_states():
    from superserve.tui import BorderEffect
    regular = BorderEffect("#8a8a8a", gradient=False)
    color, top, bottom = regular.frame(20, working=False)
    assert color == "#8a8a8a" and top.plain == bottom.plain == "━" * 20
    assert not regular.needs_frame(False)          # settled: no repainting
    assert regular.needs_frame(True)               # working: animate

    accel_fx = BorderEffect("#e1b30a", gradient=True, label="accelerated")
    _, top, bottom = accel_fx.frame(40, working=False)
    colors = {s.style for s in top.spans}
    assert len(colors) > 5                         # a gradient, not a flat line
    assert bottom.plain.endswith(" ⚡ accelerated ━") and len(bottom.plain) == 40
    assert len({s.style for s in bottom.spans}) > 5    # the bottom animates too
    assert accel_fx.needs_frame(False)

    regular.retarget("#e13e0a", gradient=True, label="turbo")
    regular.last -= 0.1
    c1, _, _ = regular.frame(10, False)
    assert c1 not in ("#8a8a8a", "#e13e0a")        # partway through the crossfade
    regular.last -= 1
    c2, _, _ = regular.frame(10, False)
    assert c2 == "#e13e0a"


def test_helper_that_describes_instead_of_doing_gets_one_nudge(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    replies = [_sse("Done! I added the docstrings."),
               _tool_sse("edit", {"path": str(tmp_path / "a.py"), "old_text": "x = 1",
                                  "new_text": "x = 2"}),
               _sse("Changed x.")]
    seen = []

    def fake_open(url, payload):
        seen.append(payload["messages"][-1]["content"])
        return replies.pop(0)
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"task": "set x to 2 in a.py"}, _session(tmp_path=tmp_path))
    assert "haven't changed any file" in seen[1]
    assert (tmp_path / "a.py").read_text() == "x = 2\n"
    assert f"Files it changed: {tmp_path / 'a.py'}" in out and "check the changes" in out


def test_read_only_helpers_are_not_nudged(tmp_path):
    calls = []
    with no_servers(), mock.patch.object(chat, "_open",
                                         lambda u, p: calls.append(1) or _sse("found it")):
        accel.run_tool({"task": "where is main?", "agent": "scout"}, _session(tmp_path=tmp_path))
    assert len(calls) == 1


# ---- reliability: checks, guards, nudges, fallback ----

def test_check_python_finds_what_small_models_break(tmp_path):
    (tmp_path / "text_utils.py").write_text("def count_words(t):\n    return len(t)\n")
    (tmp_path / "report.py").write_text("from text_utils import word_count\n")
    (tmp_path / "shapes.py").write_text(
        'import math\n"""Area."""\ndef area(r):\n    return math.pi * r\n\n\ndef area(r):\n    return 1\n')
    (tmp_path / "money.py").write_text("def add_tax(a, rate):\n    return round(a * rate, ndigits)\n")
    (tmp_path / "bad.py").write_text("def x(:\n")
    found = accel.check_python(["text_utils.py", "shapes.py", "money.py", "bad.py"], str(tmp_path))
    text = "\n".join(found)
    assert "report.py line 1: imports word_count from text_utils" in text
    assert "area is defined twice" in text
    assert "isn't a docstring" in text
    assert "add_tax uses ndigits, which isn't defined" in text
    assert "bad.py line 1: syntax error" in text
    (tmp_path / "ok.py").write_text(
        "import os\nX = 1\ndef f(a, *b, **c):\n    '''Doc.'''\n    y = [i for i in b]\n"
        "    try:\n        pass\n    except OSError as e:\n        print(e, os.sep, X, y, c)\n"
        "    return lambda z: z + a\n")
    assert accel.check_python(["ok.py"], str(tmp_path)) == []


def test_named_files_come_with_the_task(tmp_path):
    (tmp_path / "money.py").write_text("def f():\n    return 2\n")
    payloads = []
    with no_servers(), mock.patch.object(chat, "_open",
                                         lambda u, p: payloads.append(p) or _sse("ok")):
        accel.run_tool({"task": "change money.py", "agent": "scout"}, _session(tmp_path=tmp_path))
    first = payloads[0]["messages"][1]["content"]
    assert first.startswith("Task: change money.py") and "   2|     return 2" in first


def test_no_blind_overwrites(tmp_path):
    (tmp_path / "keep.py").write_text("important = True\n")
    replies = [_tool_sse("write", {"path": str(tmp_path / "keep.py"), "content": "x = 1\n"}),
               _sse("done")]
    with no_servers(), mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)
                                         if replies else _sse("done")):
        accel.run_tool({"task": "tidy up"}, _session(tmp_path=tmp_path))
    assert (tmp_path / "keep.py").read_text() == "important = True\n"


def test_edits_sent_with_the_first_read_are_held_back(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    replies = [io.BytesIO(("data: " + json.dumps({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "r", "function": {"name": "read", "arguments": json.dumps({"path": str(f)})}},
        {"index": 1, "id": "e", "function": {"name": "edit", "arguments": json.dumps(
            {"path": str(f), "old_text": "x = 1", "new_text": "x = 2"})}}]}}]})
        + "\n\ndata: [DONE]\n\n").encode()), _sse("ok")]
    history = [{"role": "user", "content": "go"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        chat.agent_turn("http://h", "m", history)
    assert f.read_text() == "x = 1\n"
    assert "Not applied" in history[-2]["content"]
    # ...but not when the model has already seen the file
    history = [{"role": "user", "content": "go"}]
    calls = [_tool_sse("edit", {"path": str(f), "old_text": "x = 1", "new_text": "x = 2"}), _sse("ok")]
    with mock.patch.object(chat, "_open", lambda u, p: calls.pop(0)):
        chat.agent_turn("http://h", "m", history, seen_paths=[str(f)])
    assert f.read_text() == "x = 2\n"


def test_whole_file_fallback_fixes_a_helper_stuck_on_edits(tmp_path):
    f = tmp_path / "money.py"
    f.write_text("def add_tax(amount, rate):\n    return round(amount * (1 + rate), 2)\n")
    fixed = "def add_tax(amount, rate, ndigits=2):\n    return round(amount * (1 + rate), ndigits)\n"
    replies = [
        _tool_sse("edit", {"path": str(f), "old_text": "rate), 2)", "new_text": "rate), ndigits)"}),
        _sse("Done."),                                   # leaves ndigits undefined
        _sse("I'll fix the signature now."),             # check round 1: no tool call
        _sse("Sure, updating it."),                      # check round 2: no tool call
        _sse("```python\n" + fixed + "```"),             # whole-file fallback
    ]
    with no_servers(), mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        ok, out = accel.run_tool({"task": "add an ndigits parameter in money.py"},
                                 _session(tmp_path=tmp_path))
    assert f.read_text() == fixed
    assert ok and "wrote the complete file" in out


def test_helper_that_stops_to_ask_is_told_to_finish(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("x = 1\ny = 1\n")
    seen = []
    replies = [_tool_sse("edit", {"path": str(f), "old_text": "x = 1", "new_text": "x = 2"}),
               _sse("Done x. Could you provide the contents for y?"),
               _tool_sse("edit", {"path": str(f), "old_text": "y = 1", "new_text": "y = 2"}),
               _sse("Done both.")]

    def fake_open(url, payload):
        seen.append(payload["messages"][-1]["content"])
        return replies.pop(0)
    with no_servers(), mock.patch.object(chat, "_open", fake_open):
        ok, out = accel.run_tool({"task": "set x and y to 2 in a.py"}, _session(tmp_path=tmp_path))
    assert any("Don't ask" in str(m) for m in seen)
    assert f.read_text() == "x = 2\ny = 2\n" and "Done both." in out


def test_missing_created_file_is_a_problem(tmp_path):
    replies = [_sse("Created the tests."), _sse("Created them, really."),
               _sse("ok"), _sse("ok"), _sse("no code here")]
    with no_servers(), mock.patch.object(chat, "_open",
                                         lambda u, p: replies.pop(0) if replies else _sse("ok")):
        ok, out = accel.run_tool({"task": "Create test_new.py with tests"},
                                 _session(tmp_path=tmp_path))
    assert not ok and "test_new.py still doesn't exist" in out


def test_stuck_helper_is_stopped_after_the_time_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(accel, "HELPER_TIME_LIMIT", 1)

    def slow(url, payload):
        time.sleep(3)
        return _sse("late")
    with no_servers(), mock.patch.object(chat, "_open", slow):
        ok, out = accel.run_tool({"task": "loop forever", "agent": "scout"},
                                 _session(tmp_path=tmp_path))
    assert not ok and "probably stuck" in out


def test_docstring_json_is_repaired():
    text = ('{"name": "edit", "arguments": {"path": "s.py", "old_text": "def a():", '
            '"new_text": "def a():\\n    """Doc."""\\n"}}')
    calls = chat._all_inline_tool_calls(text)
    assert calls and json.loads(calls[0][1])["new_text"] == 'def a():\n    """Doc."""\n'


def test_helper_replies_are_capped():
    assert chat._make_request("m", [], True, max_tokens=99)["max_tokens"] == 99
    assert "max_tokens" not in chat._make_request("m", [], True)


def test_a_helper_server_on_an_old_port_is_stopped_first(monkeypatch):
    """Helpers moved from 11435 (the pi proxy's port) to 11436."""
    assert accel.HELPER_PORT == 11436
    accel._state_path().parent.mkdir(parents=True, exist_ok=True)
    accel._state_path().write_text(json.dumps({"pid": 4242, "parallel": 2, "context": 8192}))
    stopped = []
    monkeypatch.setattr(accel, "stop_helper_server", lambda: stopped.append(1) or True)
    monkeypatch.setattr(accel, "server_up", lambda host: True)
    host = accel.ensure_helper_server({"parallel": 2, "context": 8192})
    assert stopped and host.endswith(":11436")


def test_helper_pid_check_works_without_proc(monkeypatch):
    """macOS has no /proc: the helper server is recognised through ps."""
    class NoProc:
        def __init__(self, path):
            self.path = path

        def read_text(self):
            raise FileNotFoundError(self.path)

        def exists(self):
            return False
    monkeypatch.setattr(accel, "Path", NoProc)
    seen = []

    def fake_ps(cmd, **kw):
        seen.append(cmd)
        return SimpleNamespace(stdout="/opt/homebrew/bin/ollama\n" if cmd[2] == "42" else "zsh\n")
    monkeypatch.setattr(accel.subprocess, "run", fake_ps)
    assert accel._pid_is_ollama(42) is True
    assert accel._pid_is_ollama(43) is False
    assert seen[0] == ["ps", "-p", "42", "-o", "comm="]
