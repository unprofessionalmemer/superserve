"""Notices a model that is stuck repeating itself ("cullet, cullet, cullet, ...").

Small models sometimes fall into this and never stop by themselves: the reply
then runs until the context window is full. A Guard is fed the text as it
streams in and says when its end has become the same thing over and over.
"""

import re

EVERY = 100          # look again after this many new characters
LONGEST = 1500       # the longest repeated passage looked for
PROBE = 32           # characters used to find where the passage last occurred
_CANDIDATES = 12     # earlier occurrences tried, nearest first

_ASKED = re.compile(r"\b(\d[\d,]*|hundred|thousand|many|few|several) times\b|\brepeat", re.I)


def asked_to_repeat(text):
    """Whether a message asks for repetition ("say hello 100 times")."""
    return bool(_ASKED.search(str(text or "")))


def _needed(unit, patient):
    """(characters, repeats) of `unit` in a row that count as being stuck.
    Code and data repeat themselves legitimately, so they get more room."""
    if patient:
        return 3000, 12
    if not any(c.isalnum() for c in unit):
        return 2000, 12  # rules, table borders, blank space
    return 400, (4 if len(unit) >= 100 else 8)


def find(text, patient=False):
    """(start, period) if `text` ends in a loop, else None: from `start` on
    it's the same `period` characters again and again."""
    n = len(text)
    if n < 400:
        return None
    probe, end = text[-PROBE:], n - 1
    for _ in range(_CANDIDATES):
        at = text.rfind(probe, max(0, n - PROBE - LONGEST), end)
        if at < 0:
            return None
        period = n - PROBE - at
        i = n - period - 1
        while i >= 0 and text[i] == text[i + period]:
            i -= 1
        start = i + 1
        span, repeats = _needed(text[n - period:], patient)
        if n - start >= max(span, repeats * period):
            return start, period
        end = at + PROBE - 1
    return None


class Guard:
    """feed() text as it arrives; it returns True once the text is looping."""

    KEEP = 12 * LONGEST + 1000

    def __init__(self, patient=False, code=False):
        self.patient = patient or code
        self.prose = not code  # prose can still contain fenced code blocks
        self.text = ""
        self.unseen = 0
        self.found = None

    def feed(self, frag):
        self.text += frag
        self.unseen += len(frag)
        if self.unseen < EVERY:
            return False
        self.unseen = 0
        in_code = self.prose and self.text.count("```") % 2 == 1
        tail = self.text[-self.KEEP:]
        hit = find(tail, self.patient or in_code)
        if hit:
            self.found = (len(self.text) - len(tail) + hit[0], hit[1])
        return bool(hit)

    def trimmed(self):
        """The text with the passage kept once and the repeats dropped."""
        if not self.found:
            return self.text
        start, period = self.found
        return self.text[:start + period].rstrip(" \t\n,;")
