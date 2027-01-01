"""The terminal's tab/window title while SuperServe runs.

Idle it reads "superserve"; while the model works, "(Fiddling) superserve",
with a different word each turn; when an approval or a question waits for
you, "(Needs you) superserve", so a tab in the background says so.

Most terminals show the title a program sets. Konsole, by default, names a
tab "<folder> : <program>" instead, so in Konsole the tab is switched to the
program's title over D-Bus while SuperServe runs, and switched back after.
"""

import contextlib
import os
import random
import shutil
import subprocess
import sys

NAME = "superserve"
NEEDS_YOU = "Needs you"

# Shown while the model works, one picked per turn.
VERBS = (
    "Fiddling", "Tinkering", "Pondering", "Noodling", "Puzzling", "Mulling",
    "Brewing", "Wrangling", "Untangling", "Sketching", "Whittling", "Rummaging",
    "Scheming", "Tuning", "Polishing", "Juggling", "Spelunking", "Assembling",
    "Calibrating", "Musing", "Crunching", "Weaving", "Doodling", "Sifting",
    "Hammering", "Kneading", "Simmering", "Plotting", "Unraveling", "Rewiring",
    # the goofy ones
    "Sploinkering", "Bamboozling", "Flibbertigibbeting", "Discombobulating",
    "Shenaniganing", "Kerfuffling", "Lollygagging", "Hornswoggling", "Skedaddling",
    "Gallivanting", "Canoodling", "Befuddling", "Bumbling", "Wibbling", "Wobbling",
    "Bloviating", "Dillydallying", "Shmoozing", "Boondoggling", "Frolicking",
    "Gobbledygooking", "Snorkeling", "Yodeling", "Moseying", "Galumphing",
    "Flummoxing", "Hullabalooing", "Tomfoolering", "Snickerdoodling", "Zhuzhing",
    "Bonking", "Honking", "Squonking", "Blorbing", "Schlepping", "Kerplunking",
    "Razzle-dazzling", "Jiggery-pokering", "Hootenannying", "Noggin-scratching",
    "Beep-booping", "Wiggling", "Yeeting", "Vibing", "Goblin-moding",
    "Herding cats", "Consulting the rubber duck", "Reticulating splines",
    "Summoning the gremlins", "Shaking the magic 8-ball", "Microwaving a burrito",
    "Feeding the hamsters", "Untangling spaghetti",
)


def pick_verb(previous=None):
    """A word for this turn, not the same as the last one."""
    choices = [v for v in VERBS if v != previous] or list(VERBS)
    return random.choice(choices)


def text_for(status=None):
    return f"({status}) {NAME}" if status else NAME


# ---------------------------------------------------------------------------
# Konsole: let its tab show the title SuperServe sets
# ---------------------------------------------------------------------------

def _qdbus():
    for name in ("qdbus6", "qdbus-qt6", "qdbus"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _call(args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


class Konsole:
    """This Konsole tab's title format, over D-Bus."""

    def __init__(self, env=None):
        env = os.environ if env is None else env
        self.service = env.get("KONSOLE_DBUS_SERVICE")
        self.session = env.get("KONSOLE_DBUS_SESSION")
        self.qdbus = _qdbus()
        self.dbus_send = shutil.which("dbus-send")
        self.available = bool(self.service and self.session and (self.qdbus or self.dbus_send))

    def get_format(self):
        if self.qdbus:
            return _call([self.qdbus, self.service, self.session, "tabTitleFormat", "0"])
        out = _call([self.dbus_send, "--session", "--print-reply", f"--dest={self.service}",
                     self.session, "org.kde.konsole.Session.tabTitleFormat", "int32:0"])
        if out and 'string "' in out:
            return out.split('string "', 1)[1].rsplit('"', 1)[0]
        return None

    def set_format(self, fmt):
        if self.qdbus:
            return _call([self.qdbus, self.service, self.session,
                          "setTabTitleFormat", "0", fmt]) is not None
        return _call([self.dbus_send, "--session", "--print-reply", f"--dest={self.service}",
                      self.session, "org.kde.konsole.Session.setTabTitleFormat",
                      "int32:0", f"string:{fmt}"]) is not None


# ---------------------------------------------------------------------------
# The title itself
# ---------------------------------------------------------------------------

class Title:
    """Sets the title while SuperServe runs and puts everything back after.
    `writer` sends text to the terminal; the full-screen chat swaps in its
    own while it owns the screen."""

    def __init__(self, stream=None, konsole=None):
        self.stream = stream or sys.stdout
        self.on = self.stream.isatty() and os.environ.get("TERM") != "dumb"
        self.konsole = konsole if konsole is not None else (Konsole() if self.on else None)
        self.old_format = None
        self.writer = self._write
        self.shown = None
        self.status = None

    def _write(self, text):
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):
            pass

    def start(self):
        if not self.on:
            return self
        self._write("\x1b[22;0t")  # keep the current title, to put back later
        if self.konsole is not None and self.konsole.available:
            old = self.konsole.get_format()
            if old is not None and old != "%w" and self.konsole.set_format("%w"):
                self.old_format = old
        self.set()
        return self

    def set(self, status=None, mark=None):
        """Show "(status) superserve", or just "superserve". A `mark` goes in
        front: the full-screen chat's spinner, so the tab shows it's alive."""
        self.status = status
        if not self.on:
            return
        text = text_for(status)
        if mark:
            text = f"{mark} {text}"
        text = "".join(ch for ch in text if ch.isprintable())
        if text != self.shown:
            self.shown = text
            self.writer(f"\x1b]0;{text}\x07")

    @contextlib.contextmanager
    def needs_you(self):
        """"(Needs you)" while an approval or a question waits, then back."""
        before = self.status
        self.set(NEEDS_YOU)
        try:
            yield
        finally:
            self.set(before)

    def stop(self):
        if not self.on:
            return
        self.writer = self._write
        self._write("\x1b[23;0t")  # the title from before
        if self.old_format is not None:
            self.konsole.set_format(self.old_format)
            self.old_format = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


_current = None


def current():
    """The Title of the running chat (a do-nothing one outside a chat)."""
    global _current
    if _current is None:
        _current = Title(stream=_NotATerminal())
    return _current


def running(title):
    """Make `title` the one current() returns."""
    global _current
    _current = title
    return title


class _NotATerminal:
    def isatty(self):
        return False

    def write(self, text):
        pass

    def flush(self):
        pass
