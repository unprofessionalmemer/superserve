"""Fixes for problems found in an outside review of the code (one test group
per finding, numbered as in the review)."""
import ast
import gzip
import io
import json
import subprocess
import threading
import time
import urllib.request
import zlib
from http.server import ThreadingHTTPServer
from unittest import mock

import pytest

from superserve import accel, chat, cli, providers, proxy, tools, tui, update, web


# ---- 1: tool calls written in the reply ----

def test_braces_inside_json_strings_dont_hide_a_call():
    call = {"name": "write", "arguments": {"path": "a.py", "content": 'x = "{"\nd = {}}'}}
    found = chat._all_inline_tool_calls("Writing it:\n" + json.dumps(call))
    assert found == [("write", json.dumps(call["arguments"]))]


def test_a_stray_brace_before_a_call_doesnt_stop_the_search():
    text = 'Use f"{name" carefully. ' + json.dumps({"name": "bash",
                                                    "arguments": {"command": "ls"}})
    assert chat._all_inline_tool_calls(text) == [("bash", '{"command": "ls"}')]


def test_two_calls_with_braces_in_their_code_are_both_found():
    a = {"name": "write", "arguments": {"path": "a.js", "content": "function f() { return '}'; }"}}
    b = {"name": "bash", "arguments": {"command": "node a.js"}}
    found = chat._all_inline_tool_calls(json.dumps(a) + "\n" + json.dumps(b))
    assert [n for n, _ in found] == ["write", "bash"]


def test_unescaped_docstrings_are_still_repaired():
    text = '{"name": "write", "arguments": {"path": "a.py", "content": "def f():\\n    """Doc."""\\n"}}'
    found = chat._all_inline_tool_calls(text)
    assert found and found[0][0] == "write" and "Doc." in json.loads(found[0][1])["content"]


# ---- 2: arguments given as a JSON string ----

def test_string_arguments_are_not_encoded_twice():
    text = json.dumps({"name": "bash", "arguments": json.dumps({"command": "ls"})})
    assert proxy.parse_tool_call(text) == ("bash", '{"command": "ls"}')


def test_odd_arguments_still_make_an_object():
    assert proxy.parse_tool_call('{"name": "x", "arguments": "not json"}') == \
        ("x", '{"input": "not json"}')
    assert proxy.parse_tool_call('{"name": "x", "arguments": [1, 2]}') == ("x", '{"input": [1, 2]}')


def test_chat_gets_a_dict_from_string_arguments():
    content = json.dumps({"name": "bash", "arguments": json.dumps({"command": "ls"})})
    resp = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    (name, args, _id), = chat._extract_tool_calls(resp)
    assert name == "bash" and args == {"command": "ls"}


# ---- 3: the undefined-name check ----

def _undefined(src):
    return accel._undefined_names(ast.parse(src), "m.py")


def test_closures_see_the_function_around_them():
    assert _undefined("def outer(v):\n    def inner():\n        return v\n    return inner\n") == []


def test_star_imports_turn_the_check_off():
    assert _undefined("from os.path import *\ndef f():\n    return join('a', 'b')\n") == []


def test_match_captures_count_as_defined():
    src = ("def f(cmd):\n    match cmd:\n        case [x, *rest]:\n            return x, rest\n"
           "        case {'k': v, **others}:\n            return v, others\n"
           "        case str() as s:\n            return s\n")
    assert _undefined(src) == []


def test_a_nested_parameter_doesnt_hide_a_missing_name_outside():
    src = "def outer():\n    def inner(value):\n        return value\n    return value\n"
    problems = _undefined(src)
    assert len(problems) == 1 and "outer uses value" in problems[0]


def test_names_set_in_module_level_blocks_count():
    src = ("try:\n    import json as fast\nexcept ImportError:\n    fast = None\n"
           "if True:\n    LIMIT = 3\nwith open(__file__) as fh:\n    pass\n"
           "def f():\n    return fast, LIMIT, fh\n")
    assert _undefined(src) == []


def test_real_missing_names_are_still_found():
    problems = _undefined("import os\ndef f(a):\n    return os.path.join(a, missing)\n")
    assert problems == ["m.py line 3: f uses missing, which isn't defined "
                        "(missing parameter or import?)"]


def test_methods_dont_see_class_body_names_but_do_see_the_function_around():
    src = ("def make(size):\n    class Box:\n        LIMIT = 3\n"
           "        def grow(self):\n            return size + LIMIT\n    return Box\n")
    problems = _undefined(src)
    assert len(problems) == 1 and "grow uses LIMIT" in problems[0]


# ---- 4: is the proxy running (with Ollama down) ----

def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_proxy_counts_as_running_while_ollama_is_down(monkeypatch):
    class Handler(proxy.ProxyHandler):
        upstream = "http://127.0.0.1:9"  # nothing listens there

        def log_message(self, *a):
            pass
    server = _serve(Handler)
    try:
        monkeypatch.setattr(cli, "PROXY_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
        assert cli.is_proxy_running()
    finally:
        server.shutdown()
    assert not cli.is_proxy_running()  # gone: nothing answers


def test_an_older_proxy_still_counts_as_running(monkeypatch):
    err = urllib.error.HTTPError("u", 404, "not found", {}, io.BytesIO(b""))
    monkeypatch.setattr(urllib.request, "urlopen", mock.Mock(side_effect=err))
    assert cli.is_proxy_running()


# ---- 5: a reply cut off by its token cap ----

def _capped(text):
    event = {"choices": [{"delta": {"content": text}, "finish_reason": "length"}]}
    return io.BytesIO(f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())


def _done(text):
    event = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
    return io.BytesIO(f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())


def test_a_capped_reply_is_asked_to_carry_on():
    replies = [_capped("first half"), _done("second half")]
    history = [{"role": "user", "content": "write a lot"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, max_tokens=50)
    assert reply == "second half"
    assert any("length limit (50 tokens)" in str(m.get("content")) for m in history)


def test_a_reply_that_keeps_hitting_the_cap_is_marked_cut_off():
    replies = [_capped("a"), _capped("b"), _capped("c")]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", [{"role": "user", "content": "x"}],
                                max_tokens=50)
    assert reply.startswith("c") and "cut off" in reply and not replies


# ---- 6: notes in the full-screen chat ----

def test_notes_show_brackets_as_they_are_and_keep_their_colour():
    from test_tui import _plain, _run, _until

    async def t(pilot, app):
        app.events.append(("note", "failed: [/] and [bold]x[/bold]", "yellow"))
        await _until(pilot, lambda: any("failed" in _plain(n) for n in app.query(tui.Note)))
        note = [n for n in app.query(tui.Note) if "failed" in _plain(n)][0]
        assert "[/] and [bold]x[/bold]" in _plain(note)
        assert str(note.content.style) == "yellow"
    _run([], t)


def test_an_error_with_brackets_is_shown_not_crashed_on():
    from test_tui import _plain, _run, _send, _until

    def broken(*a, **k):
        raise ValueError("bad value [/red] here")

    async def t(pilot, app):
        with mock.patch.object(chat, "agent_turn", broken):
            await _send(pilot, app, "hi")
            await _until(pilot, lambda: not app.running)
        await _until(pilot, lambda: any("[/red]" in _plain(n) for n in app.query(tui.Note)))
        assert app.is_running
    _run([], t)


# ---- 7: a request body that's JSON but not an object ----

def test_proxy_answers_a_non_object_body(monkeypatch):
    class Handler(proxy.ProxyHandler):
        upstream = "http://127.0.0.1:9"

        def log_message(self, *a):
            pass
    server = _serve(Handler)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/v1/chat/completions", data=b"[]",
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:  # Ollama is down: 502, but an answer
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 502
    finally:
        server.shutdown()


# ---- 8: Esc stops a running command ----

def test_cancel_stops_a_running_command_quickly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cancel = chat.Cancel()
    threading.Timer(0.3, cancel.trigger).start()
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        tools.run_tool("bash", {"command": "sleep 30; echo late > out.txt"}, cancel=cancel)
    assert time.monotonic() - started < 3
    time.sleep(0.2)
    assert not (tmp_path / "out.txt").exists()


def test_commands_still_finish_and_time_out_normally(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert tools.run_tool("bash", {"command": "echo hi"}, cancel=chat.Cancel()) == (True, "hi\n")
    token = tools.LIMITS.set({"timeout": 1, "output": 1000})
    try:
        ok, out = tools.run_tool("bash", {"command": "sleep 10"}, cancel=chat.Cancel())
    finally:
        tools.LIMITS.reset(token)
    assert "timed out after 1s" in out


def test_chat_passes_the_stop_button_to_commands():
    seen = {}
    cancel = chat.Cancel()
    with mock.patch.object(chat.tools, "run_tool",
                           lambda n, a, cancel=None: seen.setdefault("c", cancel) or (True, "")):
        chat._run_tool("http://h", "bash", {"command": "ls"}, cancel)
    assert seen["c"] is cancel


def test_a_killed_command_isnt_waited_on_forever():
    class Stuck:
        stdout, stderr = io.StringIO(), io.StringIO()
        waited = False

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired("x", timeout)

        def wait(self, timeout=None):
            self.waited = True
    proc = Stuck()
    tools._finish_killed(proc)
    assert proc.stdout.closed and proc.waited


# ---- 9: web pages ----

class _Resp(io.BytesIO):
    pass


def test_a_big_compressed_page_is_cut_short_not_lost(monkeypatch):
    monkeypatch.setattr(web, "MAX_DOWNLOAD", 1000)
    page = "".join(f"line {i} {i * 7919 % 10007}\n" for i in range(20000)).encode()
    packed = gzip.compress(page)
    assert len(packed) > 1001
    body = web._read_body(_Resp(packed), "gzip")
    assert body == page[:1001]
    assert web._read_body(_Resp(zlib.compress(page)), "deflate") == page[:1001]
    raw = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    assert web._read_body(_Resp(raw.compress(page) + raw.flush()), "deflate") == page[:1001]


def test_a_small_compressed_page_reads_whole():
    assert web._read_body(_Resp(gzip.compress(b"hello")), "gzip") == b"hello"


def test_broken_compression_is_a_readable_error():
    with pytest.raises(web.WebError):
        web._read_body(_Resp(b"not gzip at all" * 10), "gzip")


def _title(html):
    ex = web._TextExtractor("http://x/")
    ex.feed(html)
    return ex.title.strip()


def test_an_icons_title_isnt_the_pages():
    assert _title("<html><body><svg><title>icon</title></svg><p>hi</p></body></html>") == ""
    assert _title("<html><head><title>Real</title></head><body><svg><title>icon</title>"
                  "</svg></body></html>") == "Real"
    assert _title("<html><body><svg><title>icon</title></svg></body></html>"
                  "<title>Late</title>") == "Late"


# ---- 10: agent_turn arguments ----

def test_agent_turn_takes_its_arguments_by_name():
    seen = {}
    with mock.patch.object(chat, "_agent_turn", lambda **kw: seen.update(kw) or "ok"):
        assert chat.agent_turn(host="http://h", model="m", history=[]) == "ok"
    assert isinstance(seen["cancel"], chat.Cancel)


def test_agent_turn_makes_a_cancel_when_given_none_by_position():
    seen = {}
    with mock.patch.object(chat, "_agent_turn", lambda **kw: seen.update(kw) or "ok"):
        chat.agent_turn("http://h", "m", [], None, None, None)
    assert isinstance(seen["cancel"], chat.Cancel)


# ---- 11: a second Enter while the first message is being sent ----

def test_the_app_is_busy_as_soon_as_a_message_is_sent():
    from test_tui import _run, _text_reply

    async def t(pilot, app):
        step = app.send("first")
        step.send(None)  # run send() up to its first await
        assert app.running and app.cancel is not None
        step.close()
        app.running = False
    _run([_text_reply("ok")], t)


# ---- 12: a typo in an agent's profiles ----

def test_a_misspelled_profile_doesnt_make_an_agent_available_everywhere():
    md = "---\nname: t\ndescription: d\nprofiles: [turbbo]\n---\nPrompt"
    agent = accel.parse_agent_file(md)
    assert agent.profiles == () and not agent.available_in("accelerated")
    agent = accel.parse_agent_file("---\nname: t\ndescription: d\n---\nPrompt")
    assert agent.profiles is None and agent.available_in("accelerated")


# ---- 13: a workflow's own agent models ----

def test_a_workflows_custom_agent_model_counts_for_the_helpers(tmp_path):
    from test_accel import _session, _sse, no_servers
    agents = accel.user_agents_dir()
    agents.mkdir(parents=True, exist_ok=True)
    (agents / "scout.md").write_text("---\nname: scout\ndescription: looks\n"
                                     "model: cloudy/scout-model\n---\nLook around.")
    log = []
    with no_servers(log), mock.patch.object(chat, "_open", lambda u, p: _sse("ok")):
        accel.run_tool({"workflow": {"name": "feature", "input": "add paging"}},
                       _session("accelerated", tmp_path))
    assert "cloudy/scout-model" in log[0][2]


def test_a_goals_default_agent_model_counts_for_the_helpers(tmp_path):
    from test_accel import _session, _sse, no_servers
    agents = accel.user_agents_dir()
    agents.mkdir(parents=True, exist_ok=True)
    (agents / "worker.md").write_text("---\nname: worker\ndescription: works\n"
                                      "model: cloudy/worker-model\n---\nWork.")
    log = []
    with no_servers(log), mock.patch.object(chat, "_open", lambda u, p: _sse("ok")):
        accel.run_tool({"goal": "one thing", "agent": "worker"}, _session("accelerated", tmp_path))
    assert "cloudy/worker-model" in log[0][2]


# ---- 14: failed tool calls in a resumed chat ----

def test_resumed_failures_look_like_failures():
    from test_tui import _run
    resume = {"id": "s1", "title": "t", "messages": [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "function": {"name": "edit", "arguments": '{"path": "x.py"}'}}]},
        {"role": "tool", "tool_call_id": "a", "content": "Refused: outside the project"}]}

    async def t(pilot, app):
        line = app.query(tui.ToolLine).last()
        assert line.result[1] == "red" and line.content.plain.startswith("✗")
    with mock.patch.object(chat.ChatSession, "load",
                           lambda self, data: self.history.extend(data["messages"])):
        _run([], t, resume=resume)


# ---- 15: smaller ones ----

def test_files_for_a_task_skip_a_big_one_and_take_smaller_ones_after(tmp_path):
    (tmp_path / "big.py").write_text("x" * 900)
    (tmp_path / "a.py").write_text("a" * 200)
    (tmp_path / "b.py").write_text("b" * 200)
    found = accel.files_in_task("look at a.py, big.py and b.py", str(tmp_path), 1000)
    assert [n for n, _ in found] == ["a.py", "b.py"]


def test_removing_a_model_named_twice_counts_it_once(monkeypatch):
    deleted = []
    monkeypatch.setattr(cli, "ensure_server", lambda: None)
    monkeypatch.setattr(cli, "model_details", lambda: [{"name": "m:latest", "size": 10}])
    monkeypatch.setattr(cli, "delete_model", lambda name: deleted.append(name) or True)
    monkeypatch.setattr(cli, "_in_use", lambda name: [])
    cli.cmd_models_rm(type("A", (), {"names": ["m", "m:latest"], "yes": True})())
    assert deleted == ["m:latest"]


def test_an_odd_git_count_is_a_clear_update_error(monkeypatch):
    u = update.Source.__new__(update.Source)
    answers = {"rev-parse --abbrev-ref --symbolic-full-name @{u}": "origin/main",
               "fetch --quiet": "", "rev-parse HEAD": "a", "rev-parse @{u}": "b",
               "rev-list --left-right --count HEAD...@{u}": "garbage"}

    def git(*args, timeout=120):
        return 0, answers.get(" ".join(args), ""), ""
    u.git, u.root = git, "/x"
    with pytest.raises(update.UpdateError, match="couldn't compare"):
        u.status()


def test_provider_address_message_names_both_schemes():
    with pytest.raises(ValueError, match="https:// or http://"):
        providers.set_key("openai", "k", url="ftp://x")

