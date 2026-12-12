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
