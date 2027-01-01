"""The terminal's tab title: "(Fiddling) superserve"."""
import io
from unittest import mock

from superserve import title


class Tty(io.StringIO):
    def isatty(self):
        return True


class FakeKonsole:
    available = True

    def __init__(self, fmt="%d : %n"):
        self.fmt, self.calls = fmt, []

    def get_format(self):
        return self.fmt

    def set_format(self, fmt):
        self.calls.append(fmt)
        self.fmt = fmt
        return True


def test_title_while_idle_working_and_waiting_and_put_back():
    stream, konsole = Tty(), FakeKonsole()
    with mock.patch.dict("os.environ", {"TERM": "xterm-256color"}):
        t = title.Title(stream=stream, konsole=konsole)
    with t:
        assert stream.getvalue().startswith("\x1b[22;0t")        # old title kept
        assert konsole.fmt == "%w"                              # Konsole shows ours
        assert stream.getvalue().endswith("\x1b]0;superserve\x07")
        t.set("Fiddling")
        assert stream.getvalue().endswith("\x1b]0;(Fiddling) superserve\x07")
        with t.needs_you():
            assert stream.getvalue().endswith("\x1b]0;(Needs you) superserve\x07")
        assert stream.getvalue().endswith("\x1b]0;(Fiddling) superserve\x07")
        before = stream.getvalue()
        t.set("Fiddling")                                       # unchanged: not resent
        assert stream.getvalue() == before
    assert stream.getvalue().endswith("\x1b[23;0t")              # old title back
    assert konsole.fmt == "%d : %n"                             # and Konsole's format


def test_nothing_is_written_when_not_a_terminal():
    stream, konsole = io.StringIO(), FakeKonsole()
    with title.Title(stream=stream, konsole=konsole) as t:
        t.set("Fiddling")
    assert stream.getvalue() == "" and konsole.calls == []


def test_a_new_word_each_turn():
    words = {title.pick_verb("Fiddling") for _ in range(200)}
    assert "Fiddling" not in words and len(words) > 5


def test_konsole_is_asked_over_dbus():
    env = {"KONSOLE_DBUS_SERVICE": "org.kde.konsole-1", "KONSOLE_DBUS_SESSION": "/Sessions/2"}
    calls = []

    def fake_run(args, **kw):
        calls.append(args)
        return mock.Mock(returncode=0, stdout="%d : %n\n")

    with mock.patch.object(title.shutil, "which", lambda n: "/usr/bin/qdbus6" if n == "qdbus6" else None), \
            mock.patch.object(title.subprocess, "run", fake_run):
        k = title.Konsole(env)
        assert k.available and k.get_format() == "%d : %n"
        assert k.set_format("%w")
    assert calls[1] == ["/usr/bin/qdbus6", "org.kde.konsole-1", "/Sessions/2",
                        "setTabTitleFormat", "0", "%w"]
    assert not title.Konsole({}).available  # not in Konsole


def test_full_screen_chat_titles_follow_what_it_is_doing():
    import asyncio
    import json
    from superserve import chat, tui

    shown = []

    class Recorder(title.Title):
        def __init__(self):
            super().__init__(stream=io.StringIO())
            self.on = True

        def set(self, status=None, mark=None):
            self.status = status
            shown.append(status)

    def reply(*_):
        body = f"data: {json.dumps({'choices': [{'delta': {'content': 'ok'}}]})}\n\ndata: [DONE]\n\n"
        return io.BytesIO(body.encode())

    async def main():
        title.running(Recorder())
        with mock.patch.object(chat, "_open", reply), \
                mock.patch.object(chat, "model_runtime", lambda h, m: None):
            app = tui.SuperServeApp("m", "http://h", system="sys")
            async with app.run_test() as pilot:
                app.input.load_text("hi")
                await pilot.press("enter")
                for _ in range(100):
                    await pilot.pause(0.05)
                    if not app.running:
                        break
                await pilot.pause(0.2)
                assert app.verb in title.VERBS
                assert app.verb in shown            # "(Verb) superserve" while working
                assert shown[-1] is None            # back to "superserve"

    try:
        asyncio.run(main())
    finally:
        title.running(None)
