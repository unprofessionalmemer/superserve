"""Animations: running tools, the context bar, dialogs, memory, copy feedback,
rolling numbers, spinning up, force stop, fades, the title, and the off switch."""
import io
import time

from rich.console import Console
from rich.text import Text
from textual.widgets import Static

from superserve import chat, config, memory, tui, ui
from conftest import HEALTHY
from test_tui import RUNTIME, _plain, _run, _send, _text_reply, _tool_reply, _until


def _styles(text):
    return [str(span.style) for span in text.spans]


# ---- a running tool, then its result ----

def test_a_running_tool_spins_counts_seconds_and_its_result_glows_then_settles():
    async def t(pilot, app):
        line = tui.ToolLine("bash", {"command": "sleep 5"})
        app.tool_lines.append(line)
        await app.chat_log.mount(line)
        app.set_state("wait", "running bash")
        await pilot.pause(0.15)
        shown = _plain(line)
        assert any(f in shown for f in tui.SPINNER) and "1s" not in shown
        await pilot.pause(1.0)
        assert "1s" in _plain(line)
        line.set_result("done", "dim", flash=True)
        await pilot.pause(0.1)
        icon = lambda: str(line.content.spans[0].style)  # noqa: E731
        assert "✓ bash" in _plain(line) and icon().startswith("bold #")
        await pilot.pause(line.FLASH + 0.2)                     # it glowed, now settled:
        assert icon() == "green" and line.finished_at is None
        assert not any(f in _plain(line) for f in tui.SPINNER)
    _run([], t)


def test_a_tool_waiting_for_approval_doesnt_spin():
    async def t(pilot, app):
        await _send(pilot, app, "list files")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        await pilot.pause(0.3)
        line = app.tool_lines[-1]
        assert not any(f in _plain(line) for f in tui.SPINNER)
        await pilot.press("n")
        await _until(pilot, lambda: not app.running and not app.events)
        await pilot.pause(0.1)
        assert "⊘ bash" in _plain(line)
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


def test_results_get_their_own_marks():
    async def t(pilot, app):
        lines = [tui.ToolLine("bash", {"command": "x"}) for _ in range(3)]
        for line in lines:
            await app.chat_log.mount(line)
        lines[0].set_result("fine", "dim")
        lines[1].set_result("Error: no", "red")
        lines[2].set_result("declined", "yellow")
        await pilot.pause(0.05)
        assert [_plain(x)[0] for x in lines] == ["✓", "✗", "⊘"]
    _run([], t)


# ---- the context bar ----

def test_context_bar_rolls_to_its_new_share():
    async def t(pilot, app):
        app.last_stats = {"context_tokens": 410}
        assert "10%" in app._ctx_bar(10).plain
        app.last_stats = {"context_tokens": 3686}
        mid = app._ctx_bar(10).plain
        assert "90%" not in mid
        await pilot.pause(app.ROLL + 0.1)
        assert app._ctx_bar(10).plain.startswith("▰" * 9) and "90%" in app._ctx_bar(10).plain
    _run([], t)


def test_context_colour_moves_from_green_to_yellow_to_red():
    c = tui.SuperServeApp.ctx_color
    assert c(0.3) == c(0.6) == (95, 215, 135)
    assert c(0.8) == (255, 200, 60) and c(1.0) == (255, 95, 95)
    middle = c(0.7)
    assert middle not in (c(0.6), c(0.8)) and 95 < middle[0] < 255


def test_context_bar_pulses_when_the_chat_is_squeezed():
    async def t(pilot, app):
        app._context_moved(1000, 2000)
        assert app.ctx_pulse_at is None                 # just growing
        app._context_moved(3600, 1500)                  # was 88% full, then trimmed
        assert app.ctx_pulse_at is not None
        app.ctx_pulse_at = None
        app._context_moved(3500, 3950)                  # just became full
        assert app.ctx_pulse_at is not None
        app.last_stats = {"context_tokens": 3950}
        app.ctx_pulse_at = time.monotonic() - 0.2
        assert app._ctx_bar(8).spans[0].style != tui._hex(app.ctx_color(3950 / 4096))
        await pilot.pause(app.SQUEEZE + 0.1)
        app._ctx_bar(8)
        assert app.ctx_pulse_at is None
    _run([], t)


def test_a_cut_off_note_pulses_the_context_bar():
    async def t(pilot, app):
        app.events.append(("note", "the conversation filled the model's context window, "
                           "so the reply was cut off", None))
        await _until(pilot, lambda: app.ctx_pulse_at is not None)
    _run([], t)


# ---- rolling numbers ----

def test_numbers_roll_to_new_values_and_show_the_first_as_it_is():
    async def t(pilot, app):
        assert app._roll("n", 10) == 10
        assert 10 <= app._roll("n", 20) < 15
        await pilot.pause(app.ROLL + 0.05)
        assert app._roll("n", 20) == 20
        app._set_motion(False)
        assert app._roll("n", 30) == 30
    _run([], t)


def test_side_panel_speed_rolls_after_a_second_reply():
    async def t(pilot, app):
        app.last_stats = {"seconds": 1, "tokens_per_second": 10.0}
        app.refresh_details()
        assert "10.0 tok/s" in _plain(app.query_one("#p-speed", Static))
        app.last_stats = {"seconds": 1, "tokens_per_second": 50.0}
        app.refresh_details()
        assert "50.0 tok/s" not in _plain(app.query_one("#p-speed", Static))
        await _until(pilot, lambda: "50.0 tok/s" in _plain(app.query_one("#p-speed", Static)))
    _run([], t)


# ---- dialogs pulse ----

def _edge(app):
    return app.screen.query_one("#dialog").styles.border_top[1]


def test_approval_dialog_border_pulses():
    async def t(pilot, app):
        await _send(pilot, app, "list files")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        seen = set()
        for _ in range(8):
            await pilot.pause(0.12)
            seen.add(_edge(app).hex)
        assert len(seen) > 3
        await pilot.press("n")
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


def test_approval_dialog_stays_still_with_animations_off():
    config.set_value("animations", "false")

    async def t(pilot, app):
        await _send(pilot, app, "list files")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        first = _edge(app).hex
        await pilot.pause(0.5)
        assert _edge(app).hex == first
        await pilot.press("n")
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


# ---- memory getting short ----

def test_tight_is_an_early_warning():
    gb = 1024 ** 3
    assert not memory.tight(HEALTHY)
    assert memory.tight({**HEALTHY, "available": 1 * gb})           # 6% left
    assert memory.tight({**HEALTHY, "available": 3 * gb, "swap_free": 3 * gb})
    assert not memory.tight({**HEALTHY, "available": 3 * gb})       # 19%, swap untouched
    assert not memory.tight(None)
    assert abs(memory.used_share(HEALTHY) - 0.5) < 1e-9


def test_status_bar_glows_when_memory_gets_short(monkeypatch):
    monkeypatch.setattr(memory, "is_local", lambda host: True)

    async def t(pilot, app):
        await pilot.pause(0.3)
        assert "memory" not in _plain(app.query_one("#status-right", Static))
        monkeypatch.setattr(memory, "meminfo", lambda: {**HEALTHY, "available": 1024 ** 3})
        app._mem_checked = 0
        await _until(pilot, lambda: "▲ memory 94%" in _plain(app.query_one("#status-right",
                                                                            Static)))
        colours = set()
        for _ in range(6):
            await pilot.pause(0.15)
            colours.add(str(app.query_one("#status-right", Static).content.spans[0].style))
        assert len(colours) > 2  # it glows
        monkeypatch.setattr(memory, "meminfo", lambda: dict(HEALTHY))
        app._mem_checked = 0
        await _until(pilot, lambda: "memory" not in _plain(app.query_one("#status-right",
                                                                          Static)))
    _run([], t)


def test_remote_servers_dont_warn_about_this_computers_memory(monkeypatch):
    async def t(pilot, app):
        monkeypatch.setattr(memory, "meminfo", lambda: {**HEALTHY, "available": 1024 ** 3})
        app._mem_checked = 0
        app._check_memory()
        assert app.mem_tight is None  # the test app talks to http://h
    _run([], t)


# ---- copying code ----

def test_copy_says_copied_then_goes_back(monkeypatch):
    monkeypatch.setattr(tui.CodeBlock, "COPIED_FOR", 0.3)
    copied = []
    monkeypatch.setattr(tui, "copy_text", lambda app, text: copied.append(text))

    async def t(pilot, app):
        block = tui.CodeBlock("py")
        block.code = "print(1)\n"
        block.finish()
        await app.chat_log.mount(block)
        await pilot.pause(0.1)
        await pilot.click(block, offset=(block._copy_at + 3, 0))
        await pilot.pause(0.05)
        assert "✓ copied" in _plain(block) and copied == ["print(1)\n"]
        await pilot.pause(0.4)
        assert "⧉ copy" in _plain(block) and "copied" not in _plain(block)
    _run([], t)


# ---- spinning up ----

def test_side_panel_shimmers_while_a_model_spins_up(monkeypatch):
    async def t(pilot, app):
        app.runtime = None
        app.set_state("wait", chat.SPINNING_UP)
        first = app._panel_model()
        con = Console(file=io.StringIO(), width=60, color_system=None)
        con.print(first)
        assert "spinning up: loading into memory" in con.file.getvalue()
        assert "▰" * 12 in con.file.getvalue()
        bar = app._shimmer([(100, 50, 120)] * 12, "▰")
        await pilot.pause(0.2)
        assert _styles(bar) != _styles(app._shimmer([(100, 50, 120)] * 12, "▰"))
        app.runtime = dict(RUNTIME)
        bar = app._panel_model()  # the real GPU / CPU bar shimmers too
        app.set_state("idle")
    _run([], t)


# ---- force stop flashes the edges ----

def test_force_stop_flashes_the_edge_lines_red():
    fx = tui.BorderEffect("#8a8a8a", gradient=False)
    fx.frame(20, False)
    assert not fx.needs_frame(False)
    fx.flash()
    assert fx.needs_frame(False)
    color, top, _ = fx.frame(20, False)
    r, g, b = tui._rgb(color)
    assert r > g + 60  # red
    fx.flash_at = time.monotonic() - fx.FLASH - 0.01
    color, _, _ = fx.frame(20, False)
    assert color == "#8a8a8a" and fx.flash_at is None


def test_edges_stand_still_with_animations_off():
    fx = tui.BorderEffect("#e1b30a", gradient=True, label="accelerated")
    fx.motion = False
    fx.frame(30, True)
    assert not fx.needs_frame(True)  # not even while working
    fx.flash()
    assert fx.flash_at is None
    _, top, _ = fx.frame(30, True)
    assert len({str(s.style) for s in top.spans}) == 1


def test_force_stop_key_flashes(monkeypatch):
    monkeypatch.setattr(memory, "force_stop", lambda host: {})
    monkeypatch.setattr(memory, "describe", lambda result: "nothing was loaded")

    async def t(pilot, app):
        await pilot.press("ctrl+k")
        assert app.border.flash_at is not None
    _run([], t)


# ---- fades ----

def test_new_chat_lines_fade_in():
    async def t(pilot, app):
        note = tui.Note("hello")
        await app.chat_log.mount(note)
        await pilot.pause(0.05)
        assert note in app.fading and note.styles.text_opacity < 1
        await pilot.pause(tui.FadeIn.FADE + 0.15)
        assert note not in app.fading and note.styles.text_opacity == 1
    _run([], t)


def test_reply_paragraphs_fade_in_as_they_are_written():
    async def t(pilot, app):
        await _send(pilot, app, "hi")
        await _until(pilot, lambda: not app.running)
        md = app.query(tui.ReplyMarkdown).last()
        blocks = list(md.children)
        assert blocks and all(isinstance(b, tui.FadeIn) for b in blocks)
        assert "Hi" in md.source
    _run([_text_reply("Hi.\n\nSecond paragraph.")], t)


# ---- the title at start ----

def test_title_shimmers_at_start_then_settles():
    async def t(pilot, app):
        app._born = time.monotonic() - app.INTRO * 0.5
        mid = app._top_text()
        assert any(s.startswith("bold #") for s in _styles(mid))
        assert "SuperServe" in mid.plain
        app._born = time.monotonic() - app.INTRO - 0.1
        assert not any(s.startswith("bold #") for s in _styles(app._top_text()))
    _run([], t)


# ---- the off switch ----

def test_animations_off_and_on_again():
    async def t(pilot, app):
        assert app.motion and app._spin() in tui.SPINNER
        await _send(pilot, app, "/animations off")
        await pilot.pause(0.1)
        assert not app.motion and not app.border.motion
        assert app._spin() == tui.STILL and app.animation_level == "none"
        assert config.get("animations") is False and app._intro() is None
        note = tui.Note("still")
        await app.chat_log.mount(note)
        await pilot.pause(0.05)
        assert note.styles.text_opacity == 1 and note not in app.fading
        await _send(pilot, app, "/animations on")
        await pilot.pause(0.1)
        assert app.motion and app.border.motion and config.get("animations") is True
    _run([], t)


def test_animations_setting_applies_at_start():
    config.set_value("animations", "false")

    async def t(pilot, app):
        assert not app.motion and app._spin() == tui.STILL
    _run([], t)


def test_on_off_words():
    assert ui.on_off(["on"], False) is True and ui.on_off(["OFF"], True) is False
    assert ui.on_off([], True) is False and ui.on_off([], False) is True
    assert ui.on_off(["maybe"], True) is None


def test_inline_status_spins_unless_animations_are_off():
    def status():
        con = Console(file=io.StringIO(), width=80, color_system=None, force_terminal=False)
        r = ui.RichRenderer(con)
        r._label, r._since = "thinking", time.monotonic() - 2
        out = Console(file=io.StringIO(), width=80, color_system=None)
        out.print(r._render())
        return out.file.getvalue()
    assert any(f + " thinking" in status() for f in ui.SPINNER)
    config.set_value("animations", "false")
    assert "⋯ thinking 2s" in status()


def test_inline_chat_switches_animations():
    said = []
    session = chat.ChatSession("m", "http://h")
    chat._handle_slash("/animations off", session, say=said.append)
    assert config.get("animations") is False and "off" in said[-1]
    chat._handle_slash("/animations", session, say=said.append)
    assert config.get("animations") is True
    chat._handle_slash("/animations sideways", session, say=said.append)
    assert "/animations on" in said[-1]


# ---- keeping it cheap ----

class _Recorder:
    def __init__(self):
        self.layouts = []

    def update(self, content, layout=True):
        self.layouts.append(layout)


def test_frequent_redraws_skip_the_layout_unless_the_text_changes_shape():
    w = _Recorder()
    tui._paint(w, ui.Text("⠋ running 1s"))
    tui._paint(w, ui.Text("⠙ running 1s", style="red"))   # new frame, same shape
    tui._paint(w, ui.Text("⠹ running 10s"))               # wider: lay out again
    tui._paint(w, ui.Text("⠸ running 10s\nmore"))         # taller: lay out again
    assert w.layouts == [True, False, True, True]


def test_nothing_lays_out_the_screen_every_frame_while_a_reply_streams(monkeypatch):
    from textual.widget import Widget
    from test_tui import SlowStreamFor
    layouts = {}
    real = Widget.refresh

    def spy(self, *a, layout=False, **k):
        if layout:
            layouts[self.id] = layouts.get(self.id, 0) + 1
        return real(self, *a, layout=layout, **k)
    monkeypatch.setattr(Widget, "refresh", spy)

    async def t(pilot, app):
        await pilot.pause(1.0)  # past the opening shimmer
        await _send(pilot, app, "go")
        await _until(pilot, lambda: app.state == "stream")
        layouts.clear()
        await pilot.pause(1.5)  # about 20 frames
        for name in ("edge", "edge-bottom", "topbar", "status-left", "status-right", "force"):
            assert layouts.get(name, 0) <= 3, (name, layouts)
        await _until(pilot, lambda: not app.running)
    _run([SlowStreamFor(2.0)], t)


def test_a_pulsing_dialog_repaints_only_its_border(monkeypatch):
    async def t(pilot, app):
        await _send(pilot, app, "list files")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        box = app.screen.query_one("#dialog")
        whole = []
        real = box.refresh
        monkeypatch.setattr(box, "refresh", lambda *regions, **k: (
            whole.append(not regions), real(*regions, **k))[1])
        await pilot.pause(0.5)
        assert whole and not any(whole)  # only the edges, every frame
        await pilot.press("n")
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


def test_the_screen_behind_a_dialog_holds_still(monkeypatch):
    from textual.widget import Widget
    repaints = {}
    real = Widget.refresh

    def spy(self, *a, **k):
        repaints[self.id] = repaints.get(self.id, 0) + 1
        return real(self, *a, **k)

    async def t(pilot, app):
        await _send(pilot, app, "list files")   # still running: the edges would sweep
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        await pilot.pause(0.3)
        assert "(Needs you)" in _plain(app.screen_stack[0].query_one("#topbar", Static))
        monkeypatch.setattr(Widget, "refresh", spy)
        await pilot.pause(1.0)
        for name in ("edge", "edge-bottom", "topbar", "status-left", "status-right"):
            assert repaints.get(name, 0) == 0, (name, repaints)
        monkeypatch.setattr(Widget, "refresh", real)
        await pilot.press("n")
        await _until(pilot, lambda: not app.running)
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


# ---- the reply's caret ----

def _caret_in(widget):
    return tui.CARET in str(widget.render())


def test_the_caret_follows_a_streaming_reply_and_goes_when_it_ends():
    from test_tui import SlowStream

    async def t(pilot, app):
        await _send(pilot, app, "write")
        await _until(pilot, lambda: app._caret is not None)
        block = app._caret
        assert _caret_in(block)
        assert tui.CARET not in app.current_md.source           # drawn, not in the markdown
        await pilot.press("escape")
        await _until(pilot, lambda: not app.running and not app.events)
        await pilot.pause(0.1)
        assert app._caret is None and not _caret_in(block)
        assert all(tui.CARET not in m.get("content", "") for m in app.session.history
                   if isinstance(m.get("content"), str))
    _run([SlowStream()], t)


def test_the_caret_blinks_only_once_the_reply_pauses():
    async def t(pilot, app):
        await app._append_text("Hello there")
        block = app._caret
        assert block is not None and block.caret is True
        app._caret_at = time.monotonic() - tui.SuperServeApp.CARET_BLINK - 0.05
        app._blink_caret()
        assert block.caret is False                             # off: a space, same shape
        assert tui.CARET not in str(block.render())
        await app._append_text(" more")                         # writing again: solid
        assert block.caret is True
        app._set_motion(False)
        app._caret_at = time.monotonic() - tui.SuperServeApp.CARET_BLINK - 0.05
        app._blink_caret()
        assert block.caret is True                              # animations off: steady
        await app._end_reply_text()
        assert block.caret is None
    _run([], t)


def test_the_caret_sits_in_a_code_block_while_it_is_written():
    async def t(pilot, app):
        await app._append_text("```python\nx = 1\n")
        assert app._caret is app.current_code
        assert tui.CARET in _plain(app.current_code)
        await app._append_text("```\nAfter.")
        code = app.query(tui.CodeBlock).last()
        assert tui.CARET not in _plain(code)
        assert app._caret is not None and app._caret is not code
        await app._end_reply_text()
    _run([], t)


# ---- "new output below" ----

def test_new_output_while_scrolled_up_shows_a_marker_that_jumps_down():
    async def t(pilot, app):
        for i in range(60):
            await app.chat_log.mount(tui.Note(f"line {i}"))
        await pilot.pause(0.1)
        below = app.query_one("#below")
        assert below.has_class("empty")
        app.chat_log.release_anchor()
        app.chat_log.scroll_to(y=0, animate=False)
        await pilot.pause(0.05)
        app.events.append(("note", "more output", ""))
        await pilot.pause(0.15)
        assert not below.has_class("empty")
        assert "new output below" in _plain(below)
        app.jump_to_end()
        await pilot.pause(0.1)
        assert below.has_class("empty")
        assert app.chat_log.scroll_y >= app.chat_log.max_scroll_y - 1
    _run([], t)


def test_no_marker_while_following_the_end():
    async def t(pilot, app):
        for i in range(60):
            await app.chat_log.mount(tui.Note(f"line {i}"))
        await pilot.pause(0.1)
        app.events.append(("note", "more output", ""))
        await pilot.pause(0.15)
        assert app.query_one("#below").has_class("empty")
    _run([], t)


def test_the_marker_goes_when_you_scroll_back_down():
    async def t(pilot, app):
        for i in range(60):
            await app.chat_log.mount(tui.Note(f"line {i}"))
        await pilot.pause(0.1)
        app.chat_log.release_anchor()
        app.chat_log.scroll_to(y=0, animate=False)
        await pilot.pause(0.05)
        app.events.append(("note", "more output", ""))
        await pilot.pause(0.15)
        assert app.unseen
        app.chat_log.scroll_end(animate=False)
        await pilot.pause(0.2)
        assert not app.unseen and app.query_one("#below").has_class("empty")
    _run([], t)


# ---- the Files panel ----

def test_files_just_touched_glow_in_their_colour_then_settle(tmp_path):
    made, changed = tmp_path / "new.py", tmp_path / "old.py"
    changed.write_text("x")

    async def t(pilot, app):
        app._record_activity("write", {"path": str(made)})
        app._finish_activity("✓", "green")
        app._record_activity("edit", {"path": str(changed)})
        app._finish_activity("✓", "green")
        assert str(made) in app.files_created and str(changed) not in app.files_created
        glowing = app._file_path(str(made), "created")
        assert isinstance(glowing, Text) and str(glowing.style).startswith("bold #")
        panel = _console_text(app._panel_files())
        assert "created" in panel and "changed" in panel
        await pilot.pause(tui.SuperServeApp.FILE_FLASH + 0.2)
        assert app.file_flash == {}
        assert not isinstance(app._file_path(str(made), "created"), Text)
    _run([], t)


def test_files_dont_glow_with_animations_off(tmp_path):
    async def t(pilot, app):
        app._set_motion(False)
        app._record_activity("read", {"path": str(tmp_path / "a.py")})
        app._finish_activity("✓", "green")
        assert app.file_flash == {}
    _run([], t)


def _console_text(renderable):
    con = Console(file=io.StringIO(), width=80, color_system=None)
    con.print(renderable)
    return con.file.getvalue()


# ---- auto-approve ----

def test_auto_approve_badge_pulses_in_the_status_bar():
    async def t(pilot, app):
        await pilot.press("ctrl+t")
        seen = set()
        for _ in range(12):
            await pilot.pause(0.15)
            right = app._w("status-right").content
            assert "⚠ auto-approve" in right.plain
            seen.add(str(right.spans[0].style))
        assert len(seen) > 1                                    # it moves
        app._set_motion(False)
        app._paint_status_right()
        assert str(app._w("status-right").content.spans[0].style) == "bold #ffc83c"
    _run([], t)


# ---- the terminal tab's title ----

def test_the_tab_title_spins_while_working_and_blinks_when_it_needs_you():
    from superserve import title as title_mod
    shown = []

    class Recorder(title_mod.Title):
        def __init__(self):
            super().__init__(stream=io.StringIO())
            self.on = True

        def set(self, status=None, mark=None):
            shown.append((status, mark))

    async def t(pilot, app):
        app.set_state("wait", "thinking")
        await pilot.pause(0.8)
        marks = {m for s, m in shown if s == app.verb}
        assert len(marks) > 1 and marks <= set(app.TITLE_SPIN)
        app.set_state("confirm")
        shown.clear()
        await pilot.pause(1.1)
        assert {m for s, m in shown if s == title_mod.NEEDS_YOU} == {"●", "○"}
        app._set_motion(False)
        app.set_state("wait", "thinking")
        assert shown[-1] == (app.verb, None)
        app.set_state("idle")
        assert shown[-1] == (None, None)

    title_mod.running(Recorder())
    try:
        _run([], t)
    finally:
        title_mod.running(None)


def test_title_marks_go_in_front():
    class Tty(io.StringIO):
        def isatty(self):
            return True
    from superserve import title as title_mod
    stream = Tty()
    t = title_mod.Title(stream=stream, konsole=False)
    t.on = True
    t.set("Fiddling", "⠹")
    assert stream.getvalue().endswith("\x1b]0;⠹ (Fiddling) superserve\x07")


# ---- the chosen button ----

def test_the_chosen_button_flashes_before_the_dialog_closes():
    async def t(pilot, app):
        await _send(pilot, app, "list files")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        dialog = app.screen
        await pilot.press("n")
        assert dialog.query_one("#no").has_class("-chosen")
        assert app.screen is dialog                             # still open, lit up
        await pilot.press("y")                                  # too late: no second answer
        assert not dialog.query_one("#yes").has_class("-chosen")
        await _until(pilot, lambda: app.screen is not dialog)
        await _until(pilot, lambda: not app.running and not app.events)
        await pilot.pause(0.1)
        assert "⊘ bash" in _plain(app.tool_lines[-1])
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


def test_without_animations_the_dialog_closes_at_once():
    async def t(pilot, app):
        app._set_motion(False)
        await _send(pilot, app, "list files")
        await _until(pilot, lambda: isinstance(app.screen, tui.ConfirmScreen))
        dialog = app.screen
        await pilot.press("n")
        await pilot.pause(0.05)
        assert app.screen is not dialog
    _run([_tool_reply("bash", {"command": "ls"}), _text_reply("ok")], t)


# ---- references ----

def test_a_new_reference_glows_instead_of_a_notification(monkeypatch):
    notes = []

    async def t(pilot, app):
        monkeypatch.setattr(app, "notify", lambda msg, **k: notes.append(msg))
        app.session.references.append({"path": "/tmp/shot.png", "name": "shot.png",
                                       "mime": "image/png", "width": 6, "height": 3})
        app._reference_added(app.session.references[-1])
        refs = app._w("refs").content
        assert "⎘" in refs.plain and str(refs.spans[0].style).startswith("bold #")
        await pilot.pause(tui.SuperServeApp.REF_GLOW + 0.2)
        assert app.ref_glow is None
        assert str(app._w("refs").content.spans[0].style) == "cyan"
        assert notes == []
    _run([], t)
