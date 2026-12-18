"""Tests for stopping a model that is stuck repeating itself."""
import glob
import itertools
import json
import os
from unittest import mock

import pytest
from textual.widgets import Markdown

from superserve import chat, loops, tui, ui
from test_tui import _run, _send, _sse, _text_reply, _until

START = "- Limestone adds strength\n- Optional: cullet (recycled glass)"
LOOP = [START] + [", cullet"] * 2000


def _feed(text, step=7, **kw):
    g = loops.Guard(**kw)
    for i in range(0, len(text), step):
        if g.feed(text[i:i + step]):
            return g
    return None


# ---- spotting a loop ----

def test_word_loop_is_found_early_and_trimmed():
    g = _feed("".join(LOOP))
    assert g and len(g.text) < 700
    assert g.trimmed() == START + ", cullet"


@pytest.mark.parametrize("unit", [
    "ha", "I will check the file. ", "\n- item one\n- item two\n- item three",
    "The quick brown fox jumps over the lazy dog while it rains. " * 1 + "Then it waits; " * 3,
    "".join(f"Sentence {i} is about topic {i * 7}. " for i in range(30)),
])
def test_loops_of_any_length(unit):
    g = _feed("Here is the answer: " + unit * (3 + 6000 // len(unit)))
    assert g and g.trimmed().count(unit.strip(" \n,;")) <= 2


@pytest.mark.parametrize("text", [
    "| a | b |\n|---|---|\n" + "".join(f"| row {i} | yes |\n" for i in range(300)),
    "-" * 1500,
    "```python\ngrid = [" + "0, " * 700 + "]\n```\n",
    "".join(f"{i}. Step number {i}\n" for i in range(300)),
    "ha" * 60,
])
def test_ordinary_repetition_is_left_alone(text):
    assert _feed(text) is None


def test_code_gets_more_room_but_not_forever():
    assert _feed("```\n" + "<li>Item</li>\n" * 100) is None
    assert _feed("```\n" + "<li>Item</li>\n" * 1000) is not None


def test_real_source_files_are_not_loops():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = glob.glob(root + "/superserve/*.py") + glob.glob(root + "/*.md")
    assert len(files) > 10
    for path in files:
        with open(path, encoding="utf-8") as f:
            assert _feed(f.read(), step=50) is None, path


def test_asking_for_repetition():
    assert loops.asked_to_repeat("say hello 100 times")
    assert not loops.asked_to_repeat("how is glass made?")
    assert _feed("hello " * 300, patient=True) is None


# ---- the agent ----

class Out:
    def __init__(self):
        self.shown, self.notes = "", []

    def text(self, frag): self.shown += frag
    def wait(self, label="thinking"): pass
    def line(self, text, style=None): self.notes.append(text)
    def tool_call(self, name, args): self.notes.append(name)
    def tool_result(self, *a): pass
    def drop_tail(self, n): self.shown = self.shown[:-n]


class Endless:
    """Replies forever; notes whether the connection was closed."""
    def __init__(self, delta):
        self.delta, self.closed, self.sent = delta, False, 0

    def __enter__(self): return self
    def __exit__(self, *a): self.closed = True

    def __iter__(self):
        for i in itertools.count():
            self.sent = i
            assert i < 20_000, "never stopped"
            yield f"data: {json.dumps({'choices': [{'delta': self.delta(i)}]})}\n".encode()


def _turn(*replies, request="how is glass made?"):
    queue, out = list(replies), Out()
    history = [{"role": "user", "content": request}]
    with mock.patch.object(chat, "_open", lambda url, payload: queue.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, out=out)
    return reply, history, out


def test_stuck_answer_is_stopped_and_cleaned_up():
    stream = Endless(lambda i: {"content": LOOP[min(i, 1)]})
    reply, history, out = _turn(stream)
    assert stream.closed and stream.sent < 120
    assert reply == out.shown == history[-1]["content"] == START + ", cullet"
    assert "stuck repeating itself" in out.notes[-1]


@pytest.mark.parametrize("delta", [
    {"reasoning": "Wait, let me think. "},
    {"content": "<think>Wait, let me think. "},
])
def test_stuck_thinking_is_tried_again(delta):
    reply, history, out = _turn(Endless(lambda i: delta), _text_reply("Sand."))
    assert reply == "Sand." and "trying again" in out.notes[0]
    assert history[1]["content"].startswith(chat.AUTO_PREFIX)


def test_stuck_tool_call_never_runs_and_gives_up_in_the_end():
    def args(i):
        return {"tool_calls": [{"index": 0, "id": "c", "function": {
            "name": "bash" if i == 0 else "",
            "arguments": '{"command": "' if i == 0 else "echo hi; "}}]}
    with mock.patch.object(chat.tools, "run_tool") as ran:
        reply, history, out = _turn(*(Endless(args) for _ in range(3)))
    assert reply == "" and not ran.called and len(out.notes) == 3


def test_stuck_tool_call_written_as_text_never_runs():
    def text(i):
        return {"content": '{"name": "bash", "arguments": {"command": "' if i == 0
                else "echo hi; "}
    with mock.patch.object(chat.tools, "run_tool") as ran:
        reply, _, out = _turn(Endless(text), _text_reply("Sand."))
    assert reply == "Sand." and not ran.called and out.shown == "Sand."


def test_plain_renderer_takes_notices(capsys):
    r = chat._Renderer(status=False)
    r.line("stopped", "dim")
    assert "stopped" in capsys.readouterr().out


# ---- on screen ----

def test_inline_renderer_takes_back_the_repeats():
    import io
    from rich.console import Console
    con = Console(file=io.StringIO(), width=80)
    r = ui.RichRenderer(con)
    r.text("glass" + ", cullet" * 50)
    r.drop_tail(len(", cullet") * 49)
    r.line("stopped", "dim")
    assert con.file.getvalue().count("cullet") == 1


def test_full_screen_takes_back_the_repeats():
    async def t(pilot, app):
        await _send(pilot, app, "how is glass made?")
        await _until(pilot, lambda: "stuck repeating" in " ".join(
            str(n.content) for n in app.query(tui.Note)))
        shown = app.query(Markdown).last().source
        assert shown == START + ", cullet"
    _run([_sse(*({"choices": [{"delta": {"content": f}}]} for f in LOOP))], t)
