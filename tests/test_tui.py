"""Tests for the full-screen chat, driven headlessly with Textual's pilot."""
import asyncio
import io
import json
import os
import tempfile
import time
from unittest import mock

from superserve import chat, tui
from textual.widgets import Markdown, Static


RUNTIME = {"size": 10 * 1024 ** 3, "vram": 6 * 1024 ** 3, "gpu_share": 0.6,
           "context_length": 4096, "expires_at": None, "params": "14.8B", "quant": "Q4_K_M"}


def _sse(*events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return io.BytesIO(body.encode())


def _text_reply(*frags, usage=True):
    events = [{"choices": [{"delta": {"content": f}}]} for f in frags]
    if usage:
        events.append({"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 40},
                       "timings": {"predicted_per_second": 31.5, "prompt_per_second": 400,
                                   "prompt_ms": 200}})
    return _sse(*events)


def _tool_reply(name, args):
    return _sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}]}}]})


class SlowStream:
    """A reply that trickles out forever, until the reader stops."""
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def __iter__(self):
        for i in range(10_000):
            time.sleep(0.02)
            yield f'data: {json.dumps({"choices": [{"delta": {"content": f"word{i} "}}]})}\n'.encode()


def _run(replies, test, size=(120, 40), **app_kw):
    """Run the app with canned model replies, then the async test(pilot, app)."""
    queue = list(replies)

    def fake_open(url, payload):
        return queue.pop(0)

    async def main():
        with mock.patch.object(chat, "_open", fake_open), \
             mock.patch.object(chat, "model_runtime", lambda host, model: RUNTIME):
            app = tui.SuperServeApp("test-model", "http://h", system="sys", **app_kw)
            async with app.run_test(size=size) as pilot:
                await test(pilot, app)

    asyncio.run(main())


async def _until(pilot, cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        await pilot.pause(0.05)
        if cond():
            return True
    raise AssertionError("condition not met in time")


async def _send(pilot, app, text):
    app.input.load_text(text)
    await pilot.press("enter")


def _plain(widget):
    """A Static's content as plain text."""
    from rich.console import Console
    con = Console(file=io.StringIO(), width=200, color_system=None)
    con.print(widget.content)
    return con.file.getvalue()


def _texts(app, kind=Static):
    return " ".join(_plain(w) for w in app.query(kind))


def test_starts_with_welcome_and_details_panel():
    async def t(pilot, app):
        await pilot.pause(0.2)
        assert "SuperServe" in _texts(app)
        model_panel = _plain(app.query_one("#p-model", Static))
        assert "GPU 60%" in model_panel and "4,096 tokens" in model_panel
    _run([], t)


def test_message_streams_markdown_and_shows_stats():
    async def t(pilot, app):
        await _send(pilot, app, "hello")
        await _until(pilot, lambda: not app.running and app.last_stats)
        await pilot.pause(0.2)
        md = app.query(Markdown).last()
        assert "Hi" in md.source and "there" in md.source
        speed = _plain(app.query_one("#p-speed", Static))
        assert "31.5 tok/s" in speed
        ctx = _plain(app.query_one("#p-context", Static))
        assert "940 of 4,096" in ctx
        assert app.session.history[-1]["content"] == "Hi **there**."
    _run([_text_reply("Hi ", "**there**.")], t)


def test_approval_dialog_allows_tool():
    target = os.path.join(tempfile.mkdtemp(), "made.txt")

    async def t(pilot, app):
        await _send(pilot, app, "make a file")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        labels = [str(b.label) for b in app.screen.query("Button")]
        assert labels == ["Allow (y)", "Deny (n)", "Always this chat (a)"]
        await pilot.press("y")
        await _until(pilot, lambda: not app.running and not app.events)
        await pilot.pause(0.1)   # the last events drawn
        assert open(target).read() == "hi"
        files = _plain(app.query_one("#p-files", Static))
        assert "made.txt" in files
    _run([_tool_reply("write", {"path": target, "content": "hi"}), _text_reply("Done.")], t)


def test_approval_dialog_deny_with_escape():
    target = os.path.join(tempfile.mkdtemp(), "nope.txt")

    async def t(pilot, app):
        await _send(pilot, app, "make a file")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        await pilot.press("escape")  # denies; does not stop the whole reply
        await _until(pilot, lambda: not app.running and not app.events)
        await pilot.pause(0.1)   # the last events drawn
        assert not os.path.exists(target)
        assert "declined" in _texts(app)
        assert app.session.history[-1]["content"] == "OK, I won't."
    _run([_tool_reply("write", {"path": target, "content": "x"}), _text_reply("OK, I won't.")], t)


def test_escape_stops_a_reply():
    async def t(pilot, app):
        await _send(pilot, app, "write forever")
        await _until(pilot, lambda: app.state == "stream")
        await pilot.press("escape")
        await _until(pilot, lambda: not app.running)
        await pilot.pause(0.2)
        assert "stopped" in _texts(app)
        assert [m["role"] for m in app.session.history] == ["system"]  # exchange dropped
    _run([SlowStream()], t)


def test_slash_help_and_clear():
    async def t(pilot, app):
        await _send(pilot, app, "/help")
        await pilot.pause(0.2)
        assert "Ctrl+B" in _texts(app)
        await _send(pilot, app, "hello")
        await _until(pilot, lambda: not app.running and len(app.session.history) > 1)
        old_id = app.session.id
        await _send(pilot, app, "/clear")
        await pilot.pause(0.2)
        assert app.session.id != old_id
        assert len(app.query(Markdown)) == 0
    _run([_text_reply("Hi.")], t)


def test_up_arrow_recalls_previous_message():
    async def t(pilot, app):
        await _send(pilot, app, "first question")
        await _until(pilot, lambda: not app.running and len(app.session.history) > 2)
        await pilot.press("up")
        assert app.input.text == "first question"
        await pilot.press("down")
        assert app.input.text == ""
    _run([_text_reply("Answer.")], t)


def test_ctrl_j_adds_a_line_instead_of_sending():
    async def t(pilot, app):
        app.input.load_text("line one")
        app.input.move_cursor((0, 8))
        await pilot.press("ctrl+j")
        await pilot.press("x")
        assert app.input.text == "line one\nx"
        assert len(app.session.history) == 1  # nothing sent
    _run([], t)


def test_panel_toggles_and_hides_on_narrow_terminal():
    async def t(pilot, app):
        await pilot.pause(0.1)
        assert app.query_one("#side").has_class("hidden")
        await pilot.press("ctrl+b")
        assert not app.query_one("#side").has_class("hidden")
    _run([], t, size=(80, 30))


def test_resumed_chat_shows_earlier_messages():
    record = {"id": "old-1", "title": "earlier",
              "messages": [{"role": "user", "content": "what is up"},
                           {"role": "assistant", "content": "not much"}]}

    async def t(pilot, app):
        await pilot.pause(0.3)
        assert "what is up" in _texts(app)
        assert any("not much" in m.source for m in app.query(Markdown))
        assert app.session.id == "old-1"
    _run([], t, resume=record)


def test_files_panel_shows_paths_relative_to_the_chat_folder():
    async def t(pilot, app):
        app.session.cwd = "/work/proj"
        assert app._show_path("/work/proj/src/a.py") == "src/a.py"
        assert app._show_path("/elsewhere/b.py") == "/elsewhere/b.py"
    _run([], t)


# ---- questions dialog ----

from superserve import tools as _tools
from textual.widgets import Input, OptionList

TUI_QS = _tools.normalize_questions({"questions": [
    {"question": "Which style?", "header": "Style",
     "options": [{"label": "Tabs", "description": "one tab per level"}, {"label": "Spaces"}]},
    {"question": "Which checks?", "header": "Checks", "options": ["lint", "types", "tests"],
     "multi_select": True},
    {"question": "Anything else?", "header": "Notes"}]})


def _ask_reply():
    return _sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "q1", "function": {"name": "ask_user", "arguments": json.dumps(
            {"questions": [{"question": q["question"], "header": q["header"],
                            "options": [o["label"] for o in q["options"]],
                            "multi_select": q["multi"]} for q in TUI_QS]})}}]}}]})


def test_question_dialog_tabs_review_and_send():
    async def t(pilot, app):
        await _send(pilot, app, "set up formatting")
        await _until(pilot, lambda: isinstance(app.screen, tui.QuestionScreen))
        screen = app.screen
        assert "Review" in _plain(screen.query_one("#qtabs", Static))
        await pilot.press("down", "enter")          # Style: Spaces, moves on to Checks
        assert screen.page == 1 and screen.selected[0] == ["Spaces"]
        await pilot.press("1", "3")                 # Checks: lint + tests (quick picks)
        assert screen.selected[1] == ["lint", "tests"]
        await pilot.press("tab")                    # to Notes (free text only)
        assert isinstance(screen.focused, Input)
        await pilot.press(*"use ruff")              # digits/letters go into the box
        await pilot.press("enter")                  # on to Review
        assert screen.page == 3
        review = _plain(screen.query_one("#review-body", Static))
        assert "Spaces" in review and "lint, tests" in review and "use ruff" in review
        await pilot.press("enter")                  # Send answers (focused)
        await _until(pilot, lambda: not app.running)
        tool_msg = [m for m in app.session.history if m["role"] == "tool"][0]["content"]
        assert "- Style: Spaces" in tool_msg
        assert "- Checks: lint, tests" in tool_msg
        assert '- Notes: "use ruff" (their own words)' in tool_msg
        assert "cyan" in str(app.tool_lines[-1].content.spans) or "Spaces" in _plain(app.tool_lines[-1])
    _run([_ask_reply(), _text_reply("Set up with spaces and ruff.")], t)


def test_question_dialog_own_words_replace_single_choice_and_left_moves_back():
    async def t(pilot, app):
        await _send(pilot, app, "go")
        await _until(pilot, lambda: isinstance(app.screen, tui.QuestionScreen))
        screen = app.screen
        await pilot.press("enter")                  # Style: Tabs
        assert screen.selected[0] == ["Tabs"]
        await pilot.press("left")                   # back to Style
        assert screen.page == 0
        screen.query_one("#own0", Input).focus()
        await pilot.press(*"two spaces")
        assert screen.selected[0] == [] and screen.own[0] == "two spaces"
        await pilot.press("left")                   # in the box: moves the cursor, not the tab
        assert screen.page == 0
    _run([_ask_reply(), _text_reply("ok")], t)


def test_question_dialog_escape_closes_and_model_is_told():
    async def t(pilot, app):
        await _send(pilot, app, "go")
        await _until(pilot, lambda: isinstance(app.screen, tui.QuestionScreen))
        await pilot.press("escape")
        await _until(pilot, lambda: not app.running)
        tool_msg = [m for m in app.session.history if m["role"] == "tool"][0]["content"]
        assert "closed the questions" in tool_msg
        assert app.session.history[-1]["content"] == "Going with defaults."
    _run([_ask_reply(), _text_reply("Going with defaults.")], t)


# ---- thinking shown in the chat ----

class Delayed:
    """A canned reply that waits before its first chunk, like a model thinking."""
    def __init__(self, body, delay):
        self.body, self.delay = body, delay
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def __iter__(self):
        time.sleep(self.delay)
        yield from self.body.getvalue().splitlines(keepends=True)


def test_thinking_shows_in_the_chat_then_goes_away():
    async def t(pilot, app):
        await _send(pilot, app, "hello")
        await _until(pilot, lambda: app.query(tui.Thinking))
        assert "thinking" in _plain(app.query_one(tui.Thinking))
        await _until(pilot, lambda: not app.running)
        await pilot.pause(0.3)
        assert not app.query(tui.Thinking)  # no reasoning to keep: removed
        assert "Hi" in app.query(Markdown).last().source
    _run([Delayed(_text_reply("Hi."), 1.2)], t)


def test_reasoning_streams_into_the_chat_and_folds_up():
    reply = _sse({"choices": [{"delta": {"reasoning": "The user wants "}}]},
                 {"choices": [{"delta": {"reasoning": "a greeting."}}]},
                 {"choices": [{"delta": {"content": "Hello!"}}]})

    async def t(pilot, app):
        await _send(pilot, app, "hi")
        await _until(pilot, lambda: not app.running)
        await pilot.pause(0.3)
        block = app.query_one(tui.Thinking)
        text = _plain(block)
        assert "thought for" in text and "greeting" not in text
        await pilot.click(tui.Thinking)
        await pilot.pause(0.1)
        assert "The user wants a greeting." in _plain(block)
        assert app.session.history[-1]["content"] == "Hello!"
    _run([reply], t)


# ---- code blocks ----

CSS = "".join(f"  .b{i} {{ color: red; }}\n" for i in range(20))


def test_split_code():
    parts = tui.split_code("Here:\n```css\na {}\n```\nDone.\n```\nopen")
    assert parts == [("md", "Here:\n"), ("code", "css", "a {}\n"), ("md", "Done.\n"),
                     ("code", "", "open")]


def test_long_code_is_folded_into_a_block_that_expands():
    reply = _text_reply("Updated styles:\n\n``", "`css\n", CSS[:50], CSS[50:], "```\n\nDone.")

    async def t(pilot, app):
        await _send(pilot, app, "show me the css")
        await _until(pilot, lambda: not app.running)
        await pilot.pause(0.3)
        block = app.query_one(tui.CodeBlock)
        assert block.lang == "css" and block.code == CSS and not block.expanded
        head = _plain(block)
        assert "css · 20 lines" in head and ".b5" not in head
        mds = [m.source for m in app.query(Markdown)]
        assert any("Updated styles" in m for m in mds) and any("Done." in m for m in mds)
        assert not any(".b5" in m for m in mds)
        await pilot.click(tui.CodeBlock, offset=(4, 0))
        await pilot.pause(0.1)
        assert block.expanded and ".b5" in _plain(block)
    _run([reply], t)


def test_short_code_starts_open_and_copies():
    async def t(pilot, app):
        await _send(pilot, app, "how do I list files?")
        await _until(pilot, lambda: not app.running)
        await pilot.pause(0.3)
        block = app.query_one(tui.CodeBlock)
        assert block.expanded and "ls -la" in _plain(block)
        copied = []
        app.copy_to_clipboard = copied.append
        await pilot.click(tui.CodeBlock, offset=(block._copy_at + 1, 0))
        assert copied == ["ls -la\n"] and block.expanded
    _run([_text_reply("Run:\n```bash\nls -la\n```")], t)


def test_resumed_chat_folds_code_too():
    hist = [{"role": "user", "content": "css?"},
            {"role": "assistant", "content": "Here:\n```css\n" + CSS + "```"}]
    async def t(pilot, app):
        app._render_history(hist)
        await pilot.pause(0.2)
        assert not app.query_one(tui.CodeBlock).expanded
    _run([], t)


def test_ctrl_r_adds_a_reference_that_goes_with_the_next_message(tmp_path):
    from superserve import references
    from tests.test_references import png
    shot = tmp_path / "s.png"
    shot.write_bytes(png(8, 6))
    sent = []

    async def t(pilot, app):
        refs = app.query_one("#refs", Static)
        assert refs.has_class("empty")
        with mock.patch.object(references, "grab_clipboard",
                               lambda: (png(8, 6), "image/png", "clipboard")), \
             mock.patch.object(chat, "sees_images", lambda host, model: True):
            await pilot.press("ctrl+r")
            await _until(pilot, lambda: not refs.has_class("empty"))
            assert "1: clipboard, PNG 8×6" in _plain(refs)
            await _send(pilot, app, "")  # a reference alone can be sent
            await _until(pilot, lambda: not app.running and len(sent) == 1)
        assert refs.has_class("empty") and app.session.references == []
        assert "⎘ reference 1: clipboard, PNG 8×6" in _texts(app)
        first = app.session.history[1]
        assert first["content"] == "(see the reference)" and first["references"][0]["width"] == 8
        assert sent[0]["messages"][1]["content"][1]["type"] == "image_url"

    def fake_open(url, payload):
        sent.append(payload)
        return _text_reply("I see it.")

    async def main():
        with mock.patch.object(chat, "_open", fake_open), \
             mock.patch.object(chat, "model_runtime", lambda host, model: RUNTIME):
            app = tui.SuperServeApp("test-model", "http://h", system="sys")
            async with app.run_test(size=(120, 40)) as pilot:
                await t(pilot, app)
    asyncio.run(main())


def test_ctrl_r_with_nothing_on_the_clipboard_says_so():
    from superserve import references

    async def t(pilot, app):
        def empty():
            raise references.RefError("there's no image on the clipboard")
        with mock.patch.object(references, "grab_clipboard", empty), \
             mock.patch.object(app, "notify") as notify:
            await pilot.press("ctrl+r")
            await _until(pilot, lambda: notify.called)
        assert "no image on the clipboard" in notify.call_args.args[0]
        assert app.session.references == []
    _run([], t)


# -- selecting text, right-click menu, replies, copying ----------------------------------
def _mouse(app, cls, x, y, button=1):
    """A mouse event as the terminal sends it: to the app, with no widget
    attached (pilot.mouse_down would skip that step and hide bugs)."""
    app.post_message(cls(None, x, y, 0, 0, button, False, False, False,
                         screen_x=x, screen_y=y))


async def _select(pilot, widget, start, end, line=0):
    """Drag over a widget's text with the left button, from column `start`
    to `end` of one of its lines."""
    from textual import events
    app, r = pilot.app, widget.region
    y = r.y + line
    _mouse(app, events.MouseDown, r.x + start, y)
    await pilot.pause(0.1)
    _mouse(app, events.MouseMove, r.x + (start + end) // 2, y)
    await pilot.pause(0.05)
    _mouse(app, events.MouseMove, r.x + end - 1, y)  # the end column is included
    await pilot.pause(0.05)
    _mouse(app, events.MouseUp, r.x + end - 1, y)
    await pilot.pause(0.2)
    return app.screen.get_selected_text()


async def _right_click(pilot, widget):
    from textual import events
    x, y = widget.region.x + 2, widget.region.y
    _mouse(pilot.app, events.MouseDown, x, y, 3)
    await pilot.pause(0.2)
    _mouse(pilot.app, events.MouseUp, x, y, 3)
    await pilot.pause(0.2)


async def _pick(pilot, app, label):
    menu = app.screen
    assert isinstance(menu, tui.ContextMenu)
    options = menu.query_one("OptionList")
    labels = [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]
    options.highlighted = labels.index(label)
    await pilot.press("enter")
    await pilot.pause(0.2)
    return labels


async def _answered(pilot, app, text="hello"):
    await _send(pilot, app, text)
    await _until(pilot, lambda: not app.running)
    await pilot.pause(0.3)
    return app.query(Markdown).last()


def test_right_click_without_a_selection_only_says_to_select():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        notes = []
        app.notify = lambda text, **kw: notes.append(text)
        await _right_click(pilot, md)
        assert not isinstance(app.screen, tui.ContextMenu)
        assert notes and "Select some text first" in notes[0]
    _run([_text_reply("Hi there, this is the reply.")], t)


def test_selected_reply_text_can_be_copied():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        assert await _select(pilot, md, 0, 8) == "Hi there"
        copied = []
        app.copy_to_clipboard = copied.append
        await _right_click(pilot, md)
        labels = await _pick(pilot, app, "Copy")
        assert labels == ["Reply", "Copy", "Elaborate"]
        assert copied == ["Hi there"]
        assert not app.screen.get_selected_text()  # done with the selection
    _run([_text_reply("Hi there, ", "this is the reply.")], t)


def test_reply_quotes_the_selection_in_the_next_message():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        assert await _select(pilot, md, 0, 11) == "First point"
        await _right_click(pilot, md)
        await _pick(pilot, app, "Reply")
        assert "replying to: First point" in _plain(app.query_one("#replying", Static))
        await _send(pilot, app, "why?")
        await _until(pilot, lambda: not app.running and len(app.session.history) >= 4)
        user = [m for m in app.session.history if m["role"] == "user"][-1]
        assert user["content"] == "> First point\n\nwhy?"
        assert app.replying_to is None
    _run([_text_reply("First point. Second point."), _text_reply("Because.")], t)


def test_clicking_the_reply_line_cancels_it():
    async def t(pilot, app):
        app.set_replying("something")
        await pilot.pause(0.1)
        await pilot.click("#replying")
        await pilot.pause(0.1)
        assert app.replying_to is None
        assert app.query_one("#replying").has_class("empty")
    _run([], t)


def test_elaborate_asks_about_the_selection_straight_away():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        await _select(pilot, md, 0, 5)
        await _right_click(pilot, md)
        await _pick(pilot, app, "Elaborate")
        await _until(pilot, lambda: not app.running and len(app.session.history) >= 4)
        user = [m for m in app.session.history if m["role"] == "user"][-1]
        assert user["content"].startswith("Elaborate on this part of your reply")
        assert user["content"].endswith("> Short")
    _run([_text_reply("Short answer."), _text_reply("Longer answer.")], t)


def test_selected_code_counts_as_the_models():
    async def t(pilot, app):
        await _answered(pilot, app, "how?")
        block = app.query_one(tui.CodeBlock)
        assert await _select(pilot, block, 1, 7, line=1) == "ls -la"
        await _right_click(pilot, block)
        assert (await _pick(pilot, app, "Copy")) == ["Reply", "Copy", "Elaborate"]
    _run([_text_reply("Run:\n```bash\nls -la\n```")], t)


def test_your_own_message_only_offers_copy():
    async def t(pilot, app):
        await _answered(pilot, app, "my question")
        user = app.query(tui.UserMessage).last()
        assert await _select(pilot, user, 2, 4) == "my"
        copied = []
        app.copy_to_clipboard = copied.append
        await _right_click(pilot, user)
        assert (await _pick(pilot, app, "Copy")) == ["Copy"] and copied == ["my"]
    _run([_text_reply("ok")], t)


def test_escape_closes_the_menu_and_keeps_the_selection():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        await _select(pilot, md, 0, 5)
        await _right_click(pilot, md)
        assert isinstance(app.screen, tui.ContextMenu)
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert not isinstance(app.screen, tui.ContextMenu)
        assert app.screen.get_selected_text() == "hello"
    _run([_text_reply("hello there")], t)


def test_hold_right_click_drag_onto_an_option_and_let_go():
    from textual import events

    async def t(pilot, app):
        md = await _answered(pilot, app)
        await _select(pilot, md, 0, 2)
        copied = []
        app.copy_to_clipboard = copied.append
        x, y = md.region.x + 2, md.region.y
        _mouse(app, events.MouseDown, x, y, 3)
        await pilot.pause(0.3)
        menu = app.screen
        assert isinstance(menu, tui.ContextMenu)
        area = menu.query_one("OptionList").content_region
        target = (area.x + 1, area.y + 1)          # the second option: Copy
        _mouse(app, events.MouseMove, x + 1, y + 1, 3)
        _mouse(app, events.MouseMove, *target, 3)
        await pilot.pause(0.2)
        assert menu.query_one("OptionList").highlighted == 1
        _mouse(app, events.MouseUp, *target, 3)
        await pilot.pause(0.3)
        assert copied == ["Hi"]
        assert not isinstance(app.screen, tui.ContextMenu)
    _run([_text_reply("Hi there.")], t)


def test_letting_go_away_from_the_menu_after_a_drag_closes_it():
    from textual import events

    async def t(pilot, app):
        md = await _answered(pilot, app)
        await _select(pilot, md, 0, 2)
        copied = []
        app.copy_to_clipboard = copied.append
        x, y = md.region.x + 2, md.region.y
        _mouse(app, events.MouseDown, x, y, 3)
        await pilot.pause(0.3)
        assert isinstance(app.screen, tui.ContextMenu)
        _mouse(app, events.MouseMove, 60, 2, 3)
        _mouse(app, events.MouseUp, 60, 2, 3)
        await pilot.pause(0.3)
        assert not isinstance(app.screen, tui.ContextMenu) and copied == []
    _run([_text_reply("Hi there.")], t)


def test_a_quick_right_click_leaves_the_menu_open():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        await _select(pilot, md, 0, 2)
        await _right_click(pilot, md)  # press and release
        assert isinstance(app.screen, tui.ContextMenu)
    _run([_text_reply("Hi there.")], t)


def test_session_ids_in_slash_sessions_copy_when_clicked():
    async def t(pilot, app):
        app.session.history.append({"role": "user", "content": "first chat"})
        app.session.save()
        sid = app.session.id
        await _send(pilot, app, "/sessions")
        await pilot.pause(0.3)
        copied = []
        app.copy_to_clipboard = copied.append
        table_note = [n for n in app.query(tui.Note) if sid in _plain(n)][0]
        lines = _plain(table_note).splitlines()
        row = next(i for i, line in enumerate(lines) if sid in line)
        col = lines[row].index(sid)
        await pilot.click(table_note, offset=(col + 2, row))
        await pilot.pause(0.2)
        assert copied == [sid]
        assert "click an id to copy it" in _texts(app)
    _run([], t)


def test_ctrl_c_copies_selected_input_text_and_otherwise_stops():
    async def t(pilot, app):
        copied = []
        app.copy_to_clipboard = copied.append
        app.input.load_text("some words")
        app.input.select_all()
        await pilot.press("ctrl+c")
        assert copied == ["some words"]
    _run([], t)


def test_ctrl_c_copies_text_selected_in_the_chat():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        await _select(pilot, md, 0, 5)
        copied = []
        app.copy_to_clipboard = copied.append
        await pilot.press("ctrl+c")
        assert copied == ["hello"]
    _run([_text_reply("hello there")], t)


def test_selecting_in_a_long_code_block_leaves_out_the_line_numbers():
    code = "".join(f"x{i} = {i}\n" for i in range(1, 13))

    async def t(pilot, app):
        await _answered(pilot, app, "show me")
        block = app.query_one(tui.CodeBlock)
        block.expanded = True
        block.draw()
        await pilot.pause(0.2)
        gutter = len("12") + 2  # "10  x10 = 10"
        got = await _select(pilot, block, 1 + gutter, 1 + gutter + 6, line=10)  # "x10 = "
        assert got == "x10 = ", got
    _run([_text_reply("Here:\n```python\n" + code + "```")], t)


# -- the word in the top bar -------------------------------------------------------------
def test_top_bar_shows_the_word_while_working_and_drops_it_after():
    async def t(pilot, app):
        assert "(" not in _plain(app.query_one("#topbar", Static))
        await _send(pilot, app, "go")
        await _until(pilot, lambda: f"({app.verb}) SuperServe"
                     in _plain(app.query_one("#topbar", Static)))
        await _until(pilot, lambda: not app.running)
        await pilot.pause(0.3)
        top = _plain(app.query_one("#topbar", Static))
        assert "(" not in top and "SuperServe" in top
    _run([SlowStreamFor(0.6)], t)


def test_top_bar_says_needs_you_during_an_approval():
    async def t(pilot, app):
        await _send(pilot, app, "list files")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        await pilot.pause(0.2)
        top = app.screen_stack[0].query_one("#topbar", Static)
        assert "(Needs you) SuperServe" in _plain(top)
        await pilot.press("n")
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


def test_the_word_fades_smoothly():
    colors = [tui.SuperServeApp.word_color("work", t / 20) for t in range(0, 33)]
    assert len(set(colors)) > 10                     # many shades, not on/off
    # one full pulse later it's the same shade again
    assert tui.SuperServeApp.word_color("work", 0.3) == \
        tui.SuperServeApp.word_color("work", 0.3 + tui.SuperServeApp.PULSE)
    def brightness(c):
        return sum(int(c[i:i + 2], 16) for i in (1, 3, 5))
    steps = [abs(brightness(a) - brightness(b)) for a, b in zip(colors, colors[1:])]
    assert max(steps) < 120                          # no sudden jumps between frames


class SlowStreamFor:
    """A reply written over `seconds`, then finished."""
    def __init__(self, seconds):
        self.seconds = seconds
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def __iter__(self):
        end = time.monotonic() + self.seconds
        while time.monotonic() < end:
            time.sleep(0.05)
            yield f'data: {json.dumps({"choices": [{"delta": {"content": "word "}}]})}\n'.encode()
        yield b"data: [DONE]\n"


def test_elaborate_shows_one_short_line_in_the_chat():
    async def t(pilot, app):
        md = await _answered(pilot, app)
        await _select(pilot, md, 0, 5)
        await _right_click(pilot, md)
        await _pick(pilot, app, "Elaborate")
        await _until(pilot, lambda: not app.running and len(app.session.history) >= 4)
        line = app.query_one(tui.ElaborateLine)
        assert _plain(line).strip() == "↪ User requested elaboration: Short"
        assert len(app.query(tui.UserMessage)) == 1        # only the first message
        sent = app.session.history[-2]["content"]
        assert sent == tui.ELABORATE + "> Short"           # the model gets it all
    _run([_text_reply("Short answer."), _text_reply("Longer answer.")], t)


def test_a_resumed_chat_shows_elaborate_requests_the_same_way():
    record = {"id": "20261217-000000-abcd", "title": "caching", "messages": [
        {"role": "user", "content": "explain caching"},
        {"role": "assistant", "content": "It keeps results."},
        {"role": "user", "content": tui.ELABORATE + "> It keeps\n> results."},
        {"role": "assistant", "content": "More detail."}]}

    async def t(pilot, app):
        await pilot.pause(0.3)
        line = app.query_one(tui.ElaborateLine)
        assert "User requested elaboration: It keeps results." in _plain(line)
        assert [_plain(u).strip() for u in app.query(tui.UserMessage)] == ["› explain caching"]
    _run([], t, resume=record)


def test_long_selections_are_cut_short_in_the_line():
    line = tui.ElaborateLine("word " * 100)
    assert line.text.endswith("> " + ("word " * 100).strip())   # all of it is sent
    assert tui.elaborated(line.text) == ("word " * 100).strip()
    assert tui.elaborated("just a message") is None


def test_input_lines_follow_the_window_size():
    def lines(app):
        return {len(app.query_one(f"#{n}").content.plain) for n in ("edge", "edge-bottom")}

    async def t(pilot, app):
        await pilot.pause(0.3)
        assert lines(app) == {120}  # the whole width, like the box
        await pilot.resize_terminal(260, 50)  # maximized
        await _until(pilot, lambda: lines(app) == {260})
        await pilot.resize_terminal(90, 30)
        await _until(pilot, lambda: lines(app) == {90})
    _run([], t, size=(120, 40))


def test_both_input_lines_animate_while_working():
    def colors(app, name):
        return len({s.style for s in app.query_one(f"#{name}").content.spans})

    async def t(pilot, app):
        await _send(pilot, app, "write forever")
        await _until(pilot, lambda: app.state == "stream")
        await pilot.pause(0.3)
        assert colors(app, "edge") > 3 and colors(app, "edge-bottom") > 3
        assert app.query_one("#edge").content.spans == \
            app.query_one("#edge-bottom").content.spans
        await pilot.press("escape")
        await _until(pilot, lambda: not app.running)
    _run([SlowStream()], t)


def test_a_broken_connection_doesnt_close_the_app():
    class Dies(SlowStream):
        def __iter__(self):
            yield f'data: {json.dumps({"choices": [{"delta": {"content": "Hi "}}]})}\n'.encode()
            raise ConnectionResetError(104, "Connection reset by peer")

    async def t(pilot, app):
        await _send(pilot, app, "hi")
        await _until(pilot, lambda: "lost the connection" in _texts(app))
        assert app.is_running and not app.running
        assert [m["role"] for m in app.session.history] == ["system"]
        await _send(pilot, app, "again")  # and the chat goes on
        await _until(pilot, lambda: any("Back." in m.source for m in app.query(Markdown)))
    _run([Dies(), _text_reply("Back.")], t)


def test_an_unexpected_error_is_shown_not_a_crash(monkeypatch):
    def broken(*a, **k):
        raise ValueError("something odd")
    monkeypatch.setattr(chat, "agent_turn", broken)

    async def t(pilot, app):
        await _send(pilot, app, "hi")
        await _until(pilot, lambda: "ValueError: something odd" in _texts(app))
        assert app.is_running
    _run([], t)


# ---- transparency ----

def _paints(widget):
    bg = widget.styles.background
    return bg.a > 0 and bg.ansi is None  # an ANSI default colour is the terminal's own


def test_transparent_paints_no_backgrounds_and_switches_live():
    from superserve import config

    async def t(pilot, app):
        await pilot.pause(0.1)
        assert not app.has_class("-transparent") and _paints(app.screen)
        await _send(pilot, app, "/transparent")
        await pilot.pause(0.2)
        assert app.has_class("-transparent") and app.ansi_color is True
        assert not _paints(app.screen)
        assert not any(_paints(app.query_one(f"#{n}")) for n in ("topbar", "statusbar"))
        assert config.get("transparent") is True      # kept for next time
        await _send(pilot, app, "/transparent off")
        await pilot.pause(0.2)
        assert not app.has_class("-transparent") and app.ansi_color is None
        assert _paints(app.screen) and config.get("transparent") is False
    _run([], t)


def test_transparent_setting_applies_at_start():
    from superserve import config
    config.set_value("transparent", "true")

    async def t(pilot, app):
        await pilot.pause(0.1)
        assert app.has_class("-transparent") and not _paints(app.screen)
        dialog_bg = tui.SuperServeApp.CSS.split("#dialog {")[1].split("}")[0]
        assert "$surface" in dialog_bg  # dialogs stay readable
    _run([], t)


def test_inline_chat_explains_transparent():
    said = []
    chat._handle_slash("/transparent", chat.ChatSession("m", "http://h"), say=said.append)
    assert "full-screen" in said[0]


# ---- spinning up ----

def test_a_cold_model_says_spinning_up_until_it_writes(monkeypatch):
    monkeypatch.setattr(chat, "_cold", lambda host, model: True)

    async def t(pilot, app):
        app.load_seconds = 12.0
        await _send(pilot, app, "hello")
        await _until(pilot, lambda: app.state_label == chat.SPINNING_UP and app.query(tui.Thinking))
        await pilot.pause(0.2)
        status = _plain(app.query_one("#status-left"))
        assert "spinning up test-model" in status and "took 12s last time" in status
        assert app._top_word() == ("Spinning up", "up")
        assert "spinning up" in _plain(app.query_one(tui.Thinking))
        await _until(pilot, lambda: app.state in ("stream", "idle"))
        assert app.state_label != chat.SPINNING_UP
        await _until(pilot, lambda: not app.running)
        await pilot.pause(0.3)
    _run([Delayed(_text_reply("Hi."), 1.2)], t)



def test_ctrl_a_selects_everything_in_the_text_box():
    async def t(pilot, app):
        app.input.load_text("first line\nsecond line")
        app.input.move_cursor((1, 3))
        await pilot.press("ctrl+a")
        assert app.input.selected_text == "first line\nsecond line"
        await pilot.press("x")  # typing replaces it
        assert app.input.text == "x"
        app.input.load_text("one\ntwo")
        app.input.move_cursor((1, 2))
        await pilot.press("home")  # Home still goes to the line start
        assert app.input.cursor_location == (1, 0) and app.input.selected_text == ""
    _run([], t)


def test_ctrl_a_then_ctrl_c_copies_it_all():
    copied = []

    async def t(pilot, app):
        app.input.load_text("all of this")
        await pilot.press("ctrl+a")
        await pilot.press("ctrl+c")
        await pilot.pause(0.1)
        assert copied == ["all of this"] and not app.running
    with mock.patch.object(tui, "copy_text", lambda app, text: copied.append(text)):
        _run([], t)
