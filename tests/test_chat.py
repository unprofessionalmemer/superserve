"""Tests for chat commands and sessions."""
import contextlib
import io
import os
import json
from unittest import mock

import pytest

from superserve import chat, config


def _session(**kw):
    kw.setdefault("system", "sys")
    kw.setdefault("cwd", "/work")
    return chat.ChatSession("model-a", host="http://h", **kw)


def _run(cmd, session):
    buf = io.StringIO()
    with mock.patch.object(chat, "_out", lambda text="": buf.write(str(text) + "\n")):
        chat._handle_slash(cmd, session)
    return buf.getvalue()


def test_clear_keeps_system_prompt_and_starts_new_session():
    s = _session()
    first_id = s.id
    s.history += [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    _run("/clear", s)
    assert s.history == [{"role": "system", "content": "sys"}]
    assert s.id != first_id


def test_clear_saves_the_old_conversation():
    s = _session()
    s.history.append({"role": "user", "content": "remember me"})
    old = s.id
    _run("/clear", s)
    assert config.load_session(old)["title"] == "remember me"


def test_model_shows_current():
    with mock.patch.object(chat, "installed_models", lambda host: ["model-a", "model-b"]):
        out = _run("/model", _session())
    assert "model-a" in out and "model-b" in out


def test_model_switches_and_completes_prefix():
    s = _session()
    with mock.patch.object(chat, "installed_models", lambda host: ["model-a", "model-b:7b"]):
        _run("/model model-b", s)
    assert s.model == "model-b:7b"


def test_model_refuses_unknown():
    s = _session()
    with mock.patch.object(chat, "installed_models", lambda host: ["model-a"]):
        out = _run("/model nope", s)
    assert s.model == "model-a"
    assert "not downloaded" in out


def test_auto_toggles():
    s = _session(confirm=chat.make_confirm(interactive=True))
    _run("/auto", s)
    assert s.auto_approve
    _run("/auto", s)
    assert not s.auto_approve


def test_unknown_command():
    assert "unknown command" in _run("/nope", _session())


def test_exit_raises_system_exit():
    with pytest.raises(SystemExit):
        chat._handle_slash("/exit", _session())


def test_resume_loads_saved_messages():
    old = _session()
    old.history += [{"role": "user", "content": "earlier question"},
                    {"role": "assistant", "content": "earlier answer"}]
    old.save()
    s = _session()
    _run(f"/resume {old.id[:15]}", s)
    assert s.id == old.id
    assert s.history[0] == {"role": "system", "content": "sys"}
    assert s.history[1]["content"] == "earlier question"


def test_sessions_lists_saved():
    old = _session()
    old.history.append({"role": "user", "content": "find the bug"})
    old.save()
    buf = io.StringIO()
    from rich.console import Console
    with mock.patch("superserve.ui.console", Console(file=buf, width=200)):
        chat._handle_slash("/sessions", _session())
    assert "find the bug" in buf.getvalue()


# ---- pasting code instead of editing ----

def _paste_stream(text):
    body = f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\ndata: [DONE]\n\n"
    return io.BytesIO(body.encode())


PASTED = "Here is the updated styles.css:\n```css\nbody {\n  margin: 0;\n}\n.btn { transition: 1s; }\n```"


def test_pasted_file_is_saved_after_approval_and_the_model_carries_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "styles.css").write_text("body {\n  margin: 0;\n}\n")
    replies = [_paste_stream(PASTED), _paste_stream("Added the animations.")]
    history = [{"role": "user", "content": "let's add some animations to it"}]
    asked = []
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history,
                                confirm=lambda n, a: asked.append((n, a["path"])) or True,
                                nudge_edits=True)
    assert reply == "Added the animations."
    assert asked == [("write", str(tmp_path / "styles.css"))]
    assert (tmp_path / "styles.css").read_text() == (
        "body {\n  margin: 0;\n}\n.btn { transition: 1s; }\n")
    call = [m for m in history if m.get("tool_calls")][0]
    assert call["content"] == PASTED and call["tool_calls"][0]["function"]["name"] == "write"
    assert [m["role"] for m in history].count("tool") == 1


@pytest.mark.parametrize("asked", ["show me the css for styles.css", "how would I animate it?",
                                   "explain styles.css"])
def test_no_reminder_when_the_user_asked_to_see_code(tmp_path, monkeypatch, asked):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "styles.css").write_text("body {}\n")
    history = [{"role": "user", "content": asked}]
    assert chat._pasted_instead_of_editing(PASTED, history) is None


def test_no_reminder_without_a_real_file_or_a_real_code_block(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    history = [{"role": "user", "content": "add animations"}]
    assert chat._pasted_instead_of_editing(PASTED, history) is None  # no styles.css here
    (tmp_path / "styles.css").write_text("body {}\n")
    assert chat._pasted_instead_of_editing("Use `styles.css`:\n```\none\n```", history) is None
    assert chat._pasted_instead_of_editing(PASTED, history) == "styles.css"


def test_no_reminder_unless_asked_for():
    replies = [_paste_stream(PASTED)]
    history = [{"role": "user", "content": "add animations to styles.css"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        assert chat.agent_turn("http://h", "m", history) == PASTED


@pytest.mark.parametrize("reply", [
    "Sure, I'll add a simple animation to the buttons.",
    "Here are the steps:\n1. Create the folder.\n2. Write calc.js.\n\nLet's begin.",
    "I created index.html. Next, I'll add the styles.",
    "Let's proceed with these steps. Let me know if you need anything else.",
])
def test_stopping_at_a_plan_means_carry_on(reply):
    history = [{"role": "user", "content": "go ahead"}]
    assert "Keep going" in chat._unfinished_change(reply, history)
    assert "next reply must do it" in chat._unfinished_change(reply, history, second=True)


@pytest.mark.parametrize("reply", [
    "Which framework would you like?",
    "I created index.html, styles.css and script.js. The calculator is now ready.",
    "Done! You can now open index.html. I'll be happy to help with anything else.",
    "The function adds two numbers.",
])
def test_finished_or_asking_replies_end_the_turn(reply):
    history = [{"role": "user", "content": "make a calculator"}]
    assert chat._unfinished_change(reply, history) is None


def test_questions_from_the_user_are_answered_not_continued():
    history = [{"role": "user", "content": "how would you build it?"}]
    assert chat._unfinished_change("I'll use plain JS. Let's begin with the HTML.", history) is None


def test_it_keeps_going_until_done_and_gives_up_when_stuck(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write = ('{"name": "write", "arguments": {"path": "calc.js", "content": "x\\n"}}')
    replies = [_paste_stream("Here's the plan:\n1. Write calc.js\n\nLet's begin."),
               _paste_stream(write),
               _paste_stream("Wrote calc.js. Next, I'll add package.json."),
               _paste_stream("Let's continue."),
               _paste_stream("I'll do it now."),
               _paste_stream("never asked for")]
    history = [{"role": "user", "content": "create a calculator in this folder"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True,
                                nudge_edits=True)
    assert (tmp_path / "calc.js").exists()
    assert reply == "I'll do it now."  # two carry-ons without progress: stop there
    assert len(replies) == 1
    pushes = [m for m in history if str(m.get("content", "")).startswith(chat.AUTO_PREFIX)]
    assert len(pushes) == 3


# ---- carrying out what a reply describes ----

def _hist(asked, paths=()):
    h = []
    for i, p in enumerate(paths):
        h.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}",
                  "type": "function", "function": {"name": "write",
                                                   "arguments": json.dumps({"path": p})}}]})
    return h + [{"role": "user", "content": asked}]


def test_commands_and_new_files_go_next_to_the_project(tmp_path, monkeypatch):
    project = tmp_path / "CalcTestMk2"
    project.mkdir()
    (project / "index.html").write_text("<html></html>\n")
    monkeypatch.chdir(tmp_path)
    reply = ("First, let's create the project:\n\n```sh\nng new calc --style=css\n```\n\n"
             "Then update **script.js**:\n\n```javascript\nlet x = 1;\n```\n\n"
             "Again:\n```sh\nng new calc --style=css\n```\n"
             "Start it:\n```bash\nng serve\n```")
    actions, partial = chat._actions_in_reply(
        reply, _hist("make it in angular", [str(project / "index.html")]))
    assert actions == [("bash", {"command": "ng new calc --style=css"}),
                       ("write", {"path": str(project / "script.js"), "content": "let x = 1;\n"})]
    assert partial == []


def test_file_name_in_a_first_line_comment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    actions, _ = chat._actions_in_reply("Here:\n```js\n// app.js\nrun();\n```", _hist("add run"))
    assert actions == [("write", {"path": str(tmp_path / "app.js"), "content": "run();\n"})]


def test_parts_of_files_are_not_saved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "index.html").write_text("<html>\n" + "<p>x</p>\n" * 30 + "</html>\n")
    (tmp_path / "a.css").write_text("a {}\n")
    reply = ("Update index.html:\n```html\n<div id='history'></div>\n```\n"
             "And a.css:\n```css\n/* ... existing styles ... */\nb {}\n```")
    actions, partial = chat._actions_in_reply(reply, _hist("add a history panel"))
    assert actions == [] and partial == ["index.html", "a.css"]


@pytest.mark.parametrize("asked,reply", [
    ("how do I install it?", "Run:\n```sh\nnpm install\n```"),
    ("add a database", "Which one would you like?\n```sh\nnpm i pg\n```"),
    ("explain index.html", "index.html:\n```html\n<html></html>\n```"),
])
def test_questions_and_explanations_are_not_carried_out(tmp_path, monkeypatch, asked, reply):
    monkeypatch.chdir(tmp_path)
    assert chat._actions_in_reply(reply, _hist(asked)) == ([], [])


def test_a_refusal_skips_the_rest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reply = "Let's do it:\n```sh\necho one\n```\nThen a.txt:\n```text\nhi\n```"
    replies = [_paste_stream(reply), _paste_stream("OK, I won't.")]
    history = [{"role": "user", "content": "set it up"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        chat.agent_turn("http://h", "m", history, confirm=lambda n, a: False, nudge_edits=True)
    tools_msgs = [m["content"] for m in history if m["role"] == "tool"]
    assert tools_msgs[0] == chat.DECLINED_MESSAGE and tools_msgs[1].startswith("Skipped")
    assert not (tmp_path / "a.txt").exists()


def test_tool_calls_written_as_shell_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reply = ('Create it:\n```sh\nwrite --content "\n<p class=\\"x\\">hi</p>\n" --path ~/p/index.html\n```\n'
             'Then:\n```sh\nedit --new_text "b" --old_text "\na\n" --path a.txt\n```\n'
             'And:\n```sh\nng new calc\n```')
    actions, _ = chat._actions_in_reply(reply, _hist("make it"), done={"ng new calc"})
    assert actions == [
        ("write", {"path": os.path.expanduser("~/p/index.html"), "content": '<p class="x">hi</p>\n'}),
        ("edit", {"path": "a.txt", "new_text": "b", "old_text": "a\n"})]


@pytest.mark.parametrize("cmd", ["node src/index.js <operation> <number1> <number2>",
                                 "export API_KEY=your-api-key", "cp ... dest"])
def test_usage_examples_are_not_run(tmp_path, monkeypatch, cmd):
    monkeypatch.chdir(tmp_path)
    actions, _ = chat._actions_in_reply(f"Run it:\n```bash\n{cmd}\n```", _hist("set it up"))
    assert actions == []



# ---- never losing what's there; checking changes ----

CSS_BEFORE = "".join(f".anim{i} {{ transition: all {i}s; }}\n" for i in range(12))


def test_an_addition_is_not_saved_over_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "style.css").write_text(CSS_BEFORE)
    dark = "".join(f".d{i}.dark-mode {{ color: #fff; }}\n" for i in range(12))
    for lead in ("Update style.css:", "Add these styles to style.css:"):
        actions, partial = chat._actions_in_reply(f"{lead}\n```css\n{dark}```", _hist("dark mode"))
        assert actions == [] and partial == ["style.css"]
    actions, _ = chat._actions_in_reply(f"style.css:\n```css\n{CSS_BEFORE}{dark}```", _hist("dark mode"))
    assert actions[0][0] == "write"  # the whole file, with the new part: fine


def test_write_and_edit_say_when_code_is_lost(tmp_path):
    from superserve import tools
    f = tmp_path / "style.css"
    f.write_text(CSS_BEFORE)
    ok, out = tools.run_tool("write", {"path": str(f), "content": "body.dark { color: #fff; }\n"})
    assert "12 lines that were there before are gone" in out
    f.write_text(CSS_BEFORE)
    ok, out = tools.run_tool("write", {"path": str(f), "content": CSS_BEFORE + ".x { }\n"})
    assert "gone" not in out
    ok, out = tools.run_tool("edit", {"path": str(f), "old_text": CSS_BEFORE[:-1], "new_text": ".y {}"})
    assert "gone now" in out


def test_checks_find_unlinked_files_bad_js_and_json(tmp_path, monkeypatch):
    import shutil
    monkeypatch.chdir(tmp_path)
    (tmp_path / "index.html").write_text("<html><style>b{}</style><script src='app.js'></script></html>")
    (tmp_path / "style.css").write_text("body {}\n")
    (tmp_path / "app.js").write_text("function f( {\n")
    (tmp_path / "data.json").write_text("{nope}")
    found = chat._check_changes({str(tmp_path / n) for n in ("style.css", "app.js", "data.json")})
    text = "\n".join(found)
    assert "style.css isn't used: index.html doesn't link to it" in text
    assert "data.json: not valid JSON" in text
    assert "app.js isn't used" not in text
    if shutil.which("node"):
        assert "app.js line 2: SyntaxError" in text


def test_problems_found_after_changes_go_back_to_the_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "index.html").write_text("<html></html>\n")
    write = '{"name": "write", "arguments": {"path": "style.css", "content": "body { }\\n"}}'
    link = ('{"name": "write", "arguments": {"path": "index.html", "content": '
            '"<html><link rel=\\"stylesheet\\" href=\\"style.css\\"></html>\\n"}}')
    replies = [_paste_stream(write), _paste_stream("Added the styles."),
               _paste_stream(link), _paste_stream("Linked it.")]
    history = [{"role": "user", "content": "add some styles"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True,
                                nudge_edits=True)
    assert reply == "Linked it."
    checks = [m["content"] for m in history if "found problems" in str(m.get("content", ""))]
    assert len(checks) == 1 and "style.css isn't used" in checks[0]


def test_plan_prompt_only_for_models_that_dont_reason(monkeypatch):
    thinkers = {"ornith:9b"}
    monkeypatch.setattr(chat, "reasons_natively", lambda host, model: model in thinkers)
    s = chat.ChatSession("ornith:9b", host="http://h")
    assert "<think>" not in s.history[0]["content"]
    s.model = "qwen2.5-coder:14b"  # /model switches: the prompt follows
    assert "<think>" in s.history[0]["content"]
    s.model = "ornith:9b"
    assert "<think>" not in s.history[0]["content"]
    # a system prompt given by the caller is left as it is
    assert chat.ChatSession("qwen2.5-coder:14b", host="http://h", system="S").history[0]["content"] == "S"


@pytest.mark.real_capabilities
def test_reasons_natively_reads_capabilities(monkeypatch):
    import io, json as _json
    fresh = chat
    monkeypatch.setattr(chat, "_CAPS", {})
    real = chat.reasons_natively
    caps = {"ornith:9b": ["completion", "tools", "thinking"], "qwen2.5-coder:14b": ["completion", "tools"]}
    calls = []

    def fake_urlopen(req, timeout=None):
        model = _json.loads(req.data)["model"]
        calls.append(model)
        return io.BytesIO(_json.dumps({"capabilities": caps[model]}).encode())
    monkeypatch.setattr(fresh.urllib.request, "urlopen", fake_urlopen)
    assert real("http://x", "ornith:9b") is True
    assert real("http://x", "qwen2.5-coder:14b") is False
    assert real("http://x", "ornith:9b") is True and calls == ["ornith:9b", "qwen2.5-coder:14b"]


# ---- /limits: tool limits for one chat ----

def _tool_stream(n):
    call = {"index": 0, "id": f"c{n}", "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": f"echo {n}"})}}
    body = (f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [call]}}]})}\n\n"
            "data: [DONE]\n\n")
    return io.BytesIO(body.encode())


def _steps(n_tool_calls, **limits):
    replies = [_tool_stream(i) for i in range(n_tool_calls)] + [_paste_stream("done")]
    history = [{"role": "user", "content": "keep going"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)), \
            mock.patch.object(chat.tools, "run_tool", lambda name, args: (True, "ok")):
        return chat.agent_turn("http://h", "m", history, **limits)


def test_a_message_stops_after_the_step_cap_unless_limits_are_off():
    assert _steps(chat.MAX_AGENT_TURNS + 3) is None                       # capped
    assert _steps(chat.MAX_AGENT_TURNS + 3, max_steps=None) == "done"     # carried on


def test_limits_command_turns_them_off_for_this_chat_only(isolated_dirs, monkeypatch):
    monkeypatch.setattr(chat, "model_runtime", lambda h, m: {"context_length": 48_000})
    s = _session()
    assert s.turn_limits() == {}
    out = _run("/limits off", s)
    assert s.unlimited and "tool limits off" in out and "72,000" in out
    assert s.turn_limits() == {"max_steps": None,
                               "tool_limits": {"timeout": None, "output": 72_000}}
    assert "are off" in _run("/limits", s)
    _run("/limits on", s)
    assert not s.unlimited and s.turn_limits() == {}
    _run("/nolimits", s)
    assert s.unlimited
    _run("/clear", s)                       # a fresh conversation: normal limits
    assert not s.unlimited


def test_lifted_limits_are_kept_when_the_chat_is_resumed(isolated_dirs):
    s = _session()
    s.unlimited = True
    s.history.append({"role": "user", "content": "hi"})
    s.save()
    again = _session()
    again.load(config.load_session(s.id))
    assert again.unlimited


def test_commands_follow_the_turns_limits(monkeypatch):
    from superserve import tools
    seen = {}

    def fake_run(command, **kw):
        seen["timeout"] = kw["timeout"]
        return mock.Mock(stdout="x" * 50_000, stderr="", returncode=0)
    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    normal = tools._bash({"command": "big"})
    assert seen["timeout"] == tools.TIMEOUT_SECONDS and "truncated" in normal
    token = tools.LIMITS.set({"timeout": None, "output": 72_000})
    try:
        lifted = tools._bash({"command": "big"})
    finally:
        tools.LIMITS.reset(token)
    assert seen["timeout"] is None and lifted == "x" * 50_000
