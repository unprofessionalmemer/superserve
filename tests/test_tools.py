"""Tests for the standalone agent tools and tool-call extraction."""
import json
import os
import tempfile

from superserve.chat import _all_inline_tool_calls, _extract_tool_calls
from superserve import tools


# ---- tools.run_tool ----

def test_bash_executes_command():
    ok, out = tools.run_tool("bash", {"command": "echo tool_test_ok"})
    assert ok
    assert "tool_test_ok" in out


def test_read_file():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("line one\nline two\nline three")
        path = f.name
    ok, out = tools.run_tool("read", {"path": path})
    assert ok
    assert "line one" in out
    os.unlink(path)


def test_write_file():
    with tempfile.TemporaryDirectory() as tmp_path:
        p = os.path.join(tmp_path, "nested", "f.txt")
        ok, out = tools.run_tool("write", {"path": p, "content": "hello"})
        assert ok
        assert os.path.exists(p)
        with open(p) as fh:
            assert fh.read() == "hello"


def test_ls_directory():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "a.txt"), "w").close()
        ok, out = tools.run_tool("ls", {"path": d})
        assert ok
        assert "a.txt" in out


def test_unknown_tool():
    ok, out = tools.run_tool("nope", {})
    assert not ok
    assert "Unknown tool" in out


# ---- tool-call extraction ----

def test_extract_inline_single():
    resp = {
        "choices": [{
            "message": {"role": "assistant",
                        "content": '{"name": "bash", "arguments": {"command": "pwd"}}'},
        }]
    }
    calls = _extract_tool_calls(resp)
    assert len(calls) == 1
    assert calls[0][0] == "bash"
    assert calls[0][1]["command"] == "pwd"


def test_extract_inline_multiple():
    content = ('{"name": "write", "arguments": {"path": "/tmp/a", "content": "x"}}\n\n'
               '{"name": "bash", "arguments": {"command": "cat /tmp/a"}}')
    resp = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    calls = _extract_tool_calls(resp)
    assert len(calls) == 2
    names = [c[0] for c in calls]
    assert "write" in names and "bash" in names


def test_extract_markdown_fenced():
    content = '```json\n{"name": "ls", "arguments": {"path": "/tmp"}}\n```'
    resp = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    calls = _extract_tool_calls(resp)
    assert len(calls) == 1
    assert calls[0][0] == "ls"


def test_extract_structured():
    resp = {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "abc",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "/x"}'},
                }],
            }
        }]
    }
    calls = _extract_tool_calls(resp)
    assert len(calls) == 1
    assert calls[0][0] == "read"


def test_extract_no_tool():
    resp = {"choices": [{"message": {"role": "assistant", "content": "just text"}}]}
    assert _extract_tool_calls(resp) == []


def test_all_inline_tool_calls_concatenated_and_fenced():
    text = ('```json\n{"name": "bash", "arguments": {"command": "a"}}\n```\n'
            '{"name": "ls", "arguments": {}}')
    calls = _all_inline_tool_calls(text)
    names = [n for n, _ in calls]
    assert "bash" in names and "ls" in names


def test_build_system_injects_home():
    from superserve.chat import build_system
    s = build_system(home="/fake/home", cwd="/fake/work")
    assert "/fake/home" in s
    assert "/fake/work" in s

# ---- edit tool ----

def _tmpfile(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    f.write(text)
    f.close()
    return f.name


def test_edit_replaces_unique_snippet():
    path = _tmpfile("alpha\nbeta\ngamma\n")
    ok, out = tools.run_tool("edit", {"path": path, "old_text": "beta", "new_text": "BETA"})
    assert ok and "Edited" in out
    with open(path) as fh:
        assert fh.read() == "alpha\nBETA\ngamma\n"
    os.unlink(path)


def test_edit_refuses_ambiguous_match():
    path = _tmpfile("x = 1\nx = 1\n")
    ok, out = tools.run_tool("edit", {"path": path, "old_text": "x = 1", "new_text": "x = 2"})
    assert "appears 2 times" in out
    with open(path) as fh:
        assert fh.read() == "x = 1\nx = 1\n"
    os.unlink(path)


def test_edit_reports_missing_text():
    path = _tmpfile("hello\n")
    ok, out = tools.run_tool("edit", {"path": path, "old_text": "nope", "new_text": "x"})
    assert "not found" in out
    os.unlink(path)


def test_edit_missing_file():
    ok, out = tools.run_tool("edit", {"path": "/nonexistent/f.txt", "old_text": "a", "new_text": "b"})
    assert "no such file" in out


def test_read_limit_format_is_consistent():
    path = _tmpfile("1\n2\n3\n4\n")
    _, head = tools.run_tool("read", {"path": path, "limit": 2})
    _, tail = tools.run_tool("read", {"path": path, "limit": -1})
    assert head.startswith(f"{path}:\n1\n2") and "2 more lines" in head
    assert tail == f"{path}:\n4"
    os.unlink(path)


def test_inline_calls_get_unique_ids():
    content = ('{"name": "bash", "arguments": {"command": "a"}}\n'
               '{"name": "bash", "arguments": {"command": "b"}}')
    resp = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    ids = [c[2] for c in _extract_tool_calls(resp)]
    assert len(ids) == 2 and ids[0] != ids[1]


# ---- forgiving edits ----

def test_edit_ignores_blank_line_and_trailing_space_differences(tmp_path):
    f = tmp_path / "s.py"
    f.write_text("def a():\n    return 1\n\n\ndef b():  \n    return 2\n")
    ok, out = tools.run_tool("edit", {"path": str(f), "old_text": "def a():\n    return 1\n\n\n\ndef b():",
                                      "new_text": "def a():\n    return 10\n\n\ndef b():"})
    assert "matched ignoring whitespace" in out and "return 10" in f.read_text()
    assert "    return 2" in f.read_text()


def test_edit_reindents_when_only_indentation_differs(tmp_path):
    f = tmp_path / "s.py"
    f.write_text("class A:\n    def m(self):\n        return 1\n")
    tools.run_tool("edit", {"path": str(f), "old_text": "def m(self):\n    return 1",
                            "new_text": "def m(self):\n    return 2"})
    assert f.read_text() == "class A:\n    def m(self):\n        return 2\n"


def test_edit_undoes_double_escaped_newlines(tmp_path):
    f = tmp_path / "t.py"
    f.write_text("def word_count(t):\n    return len(t)\n")
    tools.run_tool("edit", {"path": str(f), "old_text": "def word_count(t):\\n    return len(t)",
                            "new_text": "def count_words(t):\\n    return len(t)"})
    assert f.read_text() == "def count_words(t):\n    return len(t)\n"


def test_edit_shows_the_result_and_the_closest_lines_on_a_miss(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("def split_bill(total, people):\n    return round(total / people, 2)\n")
    ok, out = tools.run_tool("edit", {"path": str(f), "old_text": "return round(total, 2)", "new_text": "x"})
    assert "not found" in out and "2|     return round(total / people, 2)" in out
    ok, out = tools.run_tool("edit", {"path": str(f), "old_text": "people, 2)", "new_text": "people, 3)"})
    assert "now reads" in out and "2|     return round(total / people, 3)" in out


def test_edit_still_refuses_ambiguous_loose_matches(tmp_path):
    f = tmp_path / "d.py"
    f.write_text("x = 1\n\ny = 2\nx = 1\n")
    ok, out = tools.run_tool("edit", {"path": str(f), "old_text": "x = 1  ", "new_text": "x = 3"})
    assert "several places" in out and f.read_text() == "x = 1\n\ny = 2\nx = 1\n"


def test_made_up_tool_and_argument_names_are_understood(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello\n")
    ok, out = tools.run_tool("replace", {"file": str(f), "old": "hello", "new": "bye"})
    assert f.read_text() == "bye\n"
    ok, out = tools.run_tool("run", {"cmd": "echo hi"})
    assert out.strip() == "hi"
    assert tools.canonical("read_file", {"file_path": "x"}) == ("read", {"path": "x"})


def test_edit_that_changes_nothing_says_so(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x = 1\n")
    ok, out = tools.run_tool("edit", {"path": str(f), "old_text": "x = 1", "new_text": "x = 1"})
    assert "nothing would change" in out


def test_commands_cannot_wait_for_typed_input():
    ok, out = tools.run_tool("bash", {"command": "read answer; echo \"got:$answer:$CI\""})
    assert out.strip() == "got::1"


# -- commands don't get the terminal ---------------------------------------------------
def test_commands_run_without_the_terminal():
    """sudo, ssh and friends read passwords from the terminal itself; they
    must not steal the chat's keys and mouse codes (they'd show up as text)."""
    from superserve import tools
    assert tools._bash({"command": "tty"}).startswith("not a tty")
    import sys
    out = tools._bash({"command": f"{sys.executable} -c \"import os; os.open('/dev/tty', os.O_RDONLY)\""})
    assert "OSError" in out  # ENXIO: "No such device or address" (Linux), "Device not configured" (macOS)


def test_sudo_asking_for_a_password_gets_a_hint(monkeypatch):
    from superserve import tools
    out = tools._bash({"command": "echo 'sudo: a terminal is required to read the password' >&2"})
    assert "Don't retry with sudo" in out and "run themselves" in out


def test_a_timed_out_command_takes_its_children_with_it(tmp_path):
    import os
    import time
    from superserve import tools
    pid_file = tmp_path / "child.pid"
    token = tools.LIMITS.set({"timeout": 0.5, "output": 1000})
    try:
        out = tools._bash({"command": f"sleep 30 & echo $! > {pid_file}; wait"})
    finally:
        tools.LIMITS.reset(token)
    assert "timed out" in out
    child = int(pid_file.read_text())
    time.sleep(0.2)
    import subprocess
    state = subprocess.run(["ps", "-p", str(child), "-o", "stat="], capture_output=True,
                           text=True).stdout.strip()   # works on Linux and macOS
    assert state == "" or state.startswith("Z")       # gone, or a zombie awaiting its parent


def test_sudo_never_asks_for_a_password(tmp_path, monkeypatch):
    """Without -n, sudo tries the password through PAM even with no terminal,
    and three tries lock the account (pam_faillock). Commands get one with -n."""
    from superserve import tools
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sudo").write_text('#!/bin/sh\necho "real sudo got: $*"\n')
    (fake / "sudo").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:/usr/bin:/bin")
    monkeypatch.setitem(tools._shims, "dir", None)
    out = tools._bash({"command": "sudo pacman -S calibre"})
    assert out.strip() == "real sudo got: -n pacman -S calibre"
    assert "real sudo got: -n -v" in tools._bash({"command": "sudo -v"})


def test_su_is_never_run(tmp_path, monkeypatch):
    from superserve import tools
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "su").write_text('#!/bin/sh\necho "REAL SU RAN"\n')
    (fake / "su").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:/usr/bin:/bin")
    monkeypatch.setitem(tools._shims, "dir", None)
    for command in ("su -c 'pacman -S calibre'", "echo hi && su root -c id", "su"):
        out = tools._bash({"command": command})
        assert "REAL SU RAN" not in out
        assert "doesn't run su" in out and "Don't retry with sudo" in out


def test_full_paths_to_su_sudo_and_doas_are_refused(tmp_path):
    from superserve import tools
    for command in ("/usr/bin/su -c id", "/bin/su", "echo x; /usr/bin/sudo pacman -S x",
                    "/usr/local/bin/doas ls", "(/usr/bin/sudo -v)"):
        out = tools._bash({"command": command})
        assert out.startswith("Error: not run:"), command
    # names that only look similar still run
    for command in ("echo /usr/bin/sudoku", "ls /usr/bin/subl 2>/dev/null; echo ok",
                    "echo summary"):
        assert not tools._bash({"command": command}).startswith("Error: not run:"), command


# ---- line ends, odd bytes, exit codes, long files ----

def test_edit_and_write_keep_windows_line_ends(tmp_path):
    f = tmp_path / "crlf.txt"
    f.write_bytes(b"line1\r\nline2\r\nline3\r\n")
    ok, out = tools.run_tool("edit", {"path": str(f), "old_text": "line2\nline3",
                                      "new_text": "LINE2\nLINE3\nline4"})
    assert ok and "Edited" in out
    assert f.read_bytes() == b"line1\r\nLINE2\r\nLINE3\r\nline4\r\n"
    tools.run_tool("write", {"path": str(f), "content": "a\nb\n"})
    assert f.read_bytes() == b"a\r\nb\r\n"


def test_unix_line_ends_stay_unix(tmp_path):
    f = tmp_path / "lf.txt"
    f.write_bytes(b"one\ntwo\n")
    tools.run_tool("edit", {"path": str(f), "old_text": "two", "new_text": "2"})
    assert f.read_bytes() == b"one\n2\n"


def test_commands_may_print_any_bytes(tmp_path):
    (tmp_path / "latin1.txt").write_bytes(b"caf\xe9\n")
    ok, out = tools.run_tool("bash", {"command": f"cat {tmp_path}/latin1.txt; echo done"})
    assert ok and "caf\ufffd" in out and "done" in out


def test_a_failing_command_says_its_exit_code():
    ok, out = tools.run_tool("bash", {"command": "echo oops; exit 3"})
    assert out == "oops\n\n(exit code 3)"
    assert tools.run_tool("bash", {"command": "echo fine"})[1] == "fine\n"


def test_long_files_are_read_in_parts(tmp_path):
    f = tmp_path / "big.txt"
    f.write_text("".join(f"line {i:06d} " + "x" * 90 + "\n" for i in range(20_000)))
    ok, out = tools.run_tool("read", {"path": str(f)})
    assert len(out) < 33_000 and "Read on with offset=" in out
    stop = int(out.rsplit("offset=", 1)[1].split(",")[0])
    ok, more = tools.run_tool("read", {"path": str(f), "offset": stop, "limit": "2"})
    assert f"line {stop - 1:06d}" in more and f"line {stop:06d}" in more
    assert "more lines" in more
    ok, tail = tools.run_tool("read", {"path": str(f), "limit": -1})
    assert "line 019999" in tail and "line 019998" not in tail
    assert "only 20000 lines" in tools.run_tool("read", {"path": str(f), "offset": 99999})[1]
