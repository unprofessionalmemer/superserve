"""Tests for the rich terminal UI."""
import io

from rich.console import Console

from superserve import ui


def _console():
    buf = io.StringIO()
    return Console(file=buf, width=80, force_terminal=False, color_system=None), buf


def test_split_markdown_at_blank_lines():
    done, pending = ui.split_markdown("Para one.\n\nPara two is still")
    assert done == "Para one.\n\n"
    assert pending == "Para two is still"


def test_split_markdown_never_inside_code_block():
    text = "Intro.\n\n```python\nx = 1\n\ny = 2\n"
    done, pending = ui.split_markdown(text)
    assert done == "Intro.\n\n"
    assert pending.startswith("```python")


def test_split_markdown_after_closed_code_block():
    text = "```\ncode\n```\n\nNext"
    done, pending = ui.split_markdown(text)
    assert done == "```\ncode\n```\n\n"
    assert pending == "Next"


def test_renderer_prints_markdown_without_raw_syntax():
    con, buf = _console()
    r = ui.RichRenderer(con)
    for frag in ["# Title\n\nSome **bold** te", "xt and `code`.\n\n- one\n- two\n"]:
        r.text(frag)
    r.end()
    out = buf.getvalue()
    assert "Title" in out and "bold" in out and "one" in out
    assert "**" not in out and "# Title" not in out


def test_renderer_tool_lines():
    con, buf = _console()
    r = ui.RichRenderer(con)
    r.text("Let me look.\n")
    r.tool_call("bash", {"command": "ls   -la"})
    r.tool_result("bash", True, "a.txt\nb.txt\nc.txt")
    r.tool_call("write", {"path": "/tmp/x.py", "content": "a\nb"})
    r.declined()
    r.end()
    out = buf.getvalue()
    assert "Let me look." in out
    assert "bash  ls -la" in out
    assert "a.txt  … +2 lines" in out
    assert "write  /tmp/x.py  (2 lines)" in out
    assert "declined" in out


def test_tool_request_panels():
    con, buf = _console()
    ui.show_tool_request("bash", {"command": "rm -rf build"}, con)
    ui.show_tool_request("edit", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"}, con)
    ui.show_tool_request("write", {"path": "/nonexistent/new.py", "content": "print(1)"}, con)
    out = buf.getvalue()
    assert "run a command" in out and "rm -rf build" in out
    assert "edit a file" in out and "-x = 1" in out and "+x = 2" in out
    assert "create a file" in out and "print(1)" in out


def test_short_path_uses_tilde():
    from pathlib import Path
    assert ui.short_path(str(Path.home() / "proj")) == "~/proj"
    assert ui.short_path("/etc") == "/etc"


def test_sessions_table_keeps_every_column_on_narrow_terminal():
    sessions = [{"id": "20261211-230910-583e", "updated": 0, "turns": 7,
                 "cwd": "/a/very/long/folder/name/that/goes/on/and/on/forever",
                 "title": "In one short sentence, what is a list comprehension?"}]
    for width in (80, 110):
        buf = io.StringIO()
        Console(file=buf, width=width).print(ui.sessions_table(sessions, width=width))
        out = buf.getvalue()
        assert "turns" in out and " 7 " in out
        assert "20261211-230910-583e" in out


def test_edit_panel_has_no_hunk_header():
    con, buf = _console()
    ui.show_tool_request("edit", {"path": "a.py", "old_text": "x", "new_text": "y"}, con)
    assert "@@" not in buf.getvalue()


def test_paragraphs_keep_blank_line_between_them():
    con, buf = _console()
    r = ui.RichRenderer(con)
    for frag in ["First para", "graph.\n\nSecond ", "paragraph.\n\nThird"]:
        r.text(frag)
    r.end()
    lines = [l.strip() for l in buf.getvalue().splitlines()]
    assert lines == ["First paragraph.", "", "Second paragraph.", "", "Third"]


def test_ctrl_c_during_drawing_is_deferred_until_done():
    import pytest
    events = []
    with ui.safe_interrupts():
        with pytest.raises(KeyboardInterrupt):
            with ui._drawing_guard():
                ui._on_sigint(2, None)  # simulate Ctrl+C mid-draw
                events.append("finished drawing")
    assert events == ["finished drawing"]


def test_ctrl_c_outside_drawing_raises_immediately():
    import pytest
    with ui.safe_interrupts():
        with pytest.raises(KeyboardInterrupt):
            ui._on_sigint(2, None)


def test_loose_list_items_get_single_blank_lines():
    con, buf = _console()
    r = ui.RichRenderer(con)
    text = "Intro.\n\n1. **A**: one.\n\n2. **B**: two.\n\nDone.\n"
    for i in range(0, len(text), 3):
        r.text(text[i:i + 3])
    r.end()
    lines = [l.strip() for l in buf.getvalue().splitlines()]
    assert lines == ["Intro.", "", "1 A: one.", "", "2 B: two.", "", "Done."]


def test_brackets_in_help_and_titles_are_shown_literally():
    from unittest import mock
    buf = io.StringIO()
    with mock.patch.object(ui, "console", Console(file=buf, width=120)):
        ui.print_help()
    assert "/model [name]" in buf.getvalue()
    sessions = [{"id": "x", "updated": 0, "turns": 1, "cwd": "/p", "title": "fix [bold] tags"}]
    buf = io.StringIO()
    Console(file=buf, width=120).print(ui.sessions_table(sessions, width=120))
    assert "fix [bold] tags" in buf.getvalue()
