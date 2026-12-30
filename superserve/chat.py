"""Standalone interactive agent for SuperServe, no pi required.

A coding-assistant REPL that talks to the local Ollama server and can actually
run tools (bash, read, write, ls) and roam the filesystem, just like pi. It
exposes that tool set to the model, executes tool calls locally, feeds the
results back, and streams the final answer.
"""

import html
import http.client
import inspect
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

from . import loops, memory, providers, tools

DEFAULT_HOST = "http://127.0.0.1:11434"
MAX_AGENT_TURNS = 12  # safety cap on number of consecutive tool-call loops

# ANSI colors (only used when stdout is a TTY).
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

DEFAULT_SYSTEM = (
    "You are SuperServe, a helpful local AI coding assistant running entirely on "
    "this computer. You have tools to run shell commands and read/write files. "
    "Use them when the user asks you to inspect or modify code, files, or the "
    "system. For ordinary questions, answer directly in text. After using a tool, "
    "briefly summarize what you did. Keep responses concise."
)


THINK_PROMPT = (
    " Before you act on a new request from the user, think first: start that reply "
    "with <think>, then 1-4 short sentences on what is being asked and your plan, "
    "then </think>, and continue in the same reply (with a tool call if the plan "
    "needs one). The user sees this as your thinking.")


def build_system(home=None, cwd=None, think=False):
    """Build the system prompt with the real home and working directory so the
    model stops guessing paths like /home/user. Pass explicit values in tests.
    With `think`, the model is asked to write a short plan in <think> tags,
    which the chat shows as its thinking (and never keeps in the history)."""
    import os as _os
    home = home if home is not None else _os.path.expanduser("~")
    cwd = cwd if cwd is not None else _os.getcwd()
    import datetime as _dt
    today = _dt.date.today()
    return (
        f"Today is {today:%A, %B} {today.day}, {today.year}. "
        "You are SuperServe, a helpful local AI coding assistant running entirely on "
        "this computer. You have tools to run shell commands and read/write files. "
        f"The user's home directory is \"{home}\" and the current working directory "
        f"is \"{cwd}\". A file or folder name that does not start with / or ~ is "
        "relative to the working directory: use it as given (for example "
        "'demo.txt', not some other folder's demo.txt). Only a well-known home "
        f"folder named on its own, like 'Documents' or 'Downloads', means \"{home}/<name>\". "
        "Use tools when the user asks you to inspect or modify code, files, or the "
        "system. To change part of an existing file, use the edit tool rather than "
        "rewriting the whole file with write. "
        "When the user asks for a change to their project, including follow-ups like "
        "'add animations to it' or 'make it blue', make the change in the files "
        "yourself with edit or write: never paste the new code into your reply for "
        "the user to copy. Show code in a reply only when the user asks to see it. "
        "Work until the task is finished: don't stop after describing a plan or one "
        "step, and don't wait for the user to say go ahead; do every step with the "
        "tools, then say briefly what you did. "
        "(If a tool call is hard to get right, you may instead give a file's complete "
        "new contents in a code block with its path on the line just above it: "
        "SuperServe saves it after the user approves.) "
        "Before starting a task that could be done in quite different ways the user "
        "hasn't chosen between (which language, framework, library or database; "
        "what to include; where things go), call the ask_user tool first with one to "
        "three short questions and 2-4 options each, instead of guessing (never "
        "write the questions in your reply: the tool shows them to the user as a "
        "dialog). For "
        "example, 'add a database to my app' should first ask which database. Don't "
        "ask when the request is already specific, when there is one obvious way, or "
        "about things you can find out with the other tools. "
        "You can search the internet with web_search and read pages with web_fetch: use "
        "them for things you don't know or that may have changed (library versions, "
        "APIs, error messages, weather, recent events), and name the pages you used. "
        "Never say you lack internet or real-time access: search instead. When a result "
        "answers the question, answer with it right away instead of offering to read more. "
        "The user may decline a tool call; if "
        "so, do not retry it, and ask what they would prefer instead. For ordinary "
        "questions, answer directly in text. After using a tool, briefly summarize "
        "what you did. Keep responses concise."
    ) + (THINK_PROMPT if think else "")

# Reuse the proxy's detection of inline JSON tool calls, which Ollama sometimes
# emits in `content` instead of the structured `tool_calls` field.
from .proxy import looks_like_tool_call, parse_tool_call  # noqa: E402


def _c(*codes):
    """Return ANSI codes if stdout is a TTY, else empty strings."""
    if not sys.stdout.isatty():
        return ("", "")
    return ("".join(codes), RESET)


def _make_request(model, messages, tools_enabled, stream=True, allowed=None, extra=(),
                  max_tokens=None, sees_images=False):
    """Build the request payload sent to Ollama's OpenAI-compatible API.
    `allowed` limits the tools offered (by name); `extra` adds definitions;
    `max_tokens` caps the length of the reply."""
    if any(m.get("references") for m in messages):
        from . import references
        messages = [references.wire(m, sees_images) if m.get("references") else m
                    for m in messages]
    payload = {"model": model, "messages": messages, "stream": stream}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if stream:
        payload["stream_options"] = {"include_usage": True}  # token counts + timings
    if tools_enabled:
        defs = list(tools.get_tool_definitions()) + list(extra)
        if allowed is not None:
            defs = [d for d in defs if d["function"]["name"] in allowed]
        if defs:
            payload["tools"] = defs
    return payload


# Who is asking for an approval right now ("helper 2 (worker)"), so the
# approval prompt can say so. Set per thread by accelerated generation.
_requester = threading.local()


def set_requester(label):
    _requester.label = label


def requester():
    return getattr(_requester, "label", None)


def _error_text(body, fallback):
    """The message in an API error body (OpenAI, Anthropic and Gemini shapes)."""
    try:
        data = json.loads(body)
    except Exception:
        return fallback
    if isinstance(data, list) and data:
        data = data[0]
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        return err.get("message") or fallback
    if isinstance(err, str):
        return err
    return fallback


def _open(url, payload, headers=None, provider=None):
    """POST JSON and return the open response, or raise RuntimeError.
    `provider` (a cloud provider's name) tailors the error hints."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                 **(headers or {})},
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        try:
            msg = _error_text(e.read().decode(), str(e))
        except Exception:
            msg = str(e)
        if provider:
            raise RuntimeError(f"{providers.label(provider)} error {e.code}: {msg}."
                               + providers.error_hint(provider, e.code)) from e
        raise RuntimeError(f"API error {e.code}: {msg}") from e
    except urllib.error.URLError as e:
        if provider:
            raise RuntimeError(f"Could not reach {providers.label(provider)} ({e.reason}). "
                               "Check your internet connection.") from e
        raise RuntimeError(f"Could not reach {url} ({e.reason}). Run `superserve up`.") from e
    except (OSError, http.client.HTTPException) as e:
        # The server closed the connection or stopped answering (it crashed,
        # was stopped, or its model ran out of memory).
        raise RuntimeError(_lost(e, provider)) from e


def _lost(error, provider=None):
    """What to tell the user when the connection to the model breaks."""
    who = providers.label(provider) if provider else "the model server"
    if isinstance(error, TimeoutError):
        return f"{who} stopped answering (no reply for 15 minutes), so the reply was dropped"
    hint = "" if provider else (": it may have crashed or run out of memory. Run "
                                "`superserve status` to check, `superserve up` to start it")
    return f"lost the connection to {who} mid-reply ({error or type(error).__name__}){hint}"


def _event_error(event):
    """The error message in a streamed event, or None. Ollama sends one when
    the model fails partway ("model runner has unexpectedly stopped")."""
    err = event.get("error")
    if not err:
        return None
    return (err.get("message") or json.dumps(err)) if isinstance(err, dict) else str(err)


def _sse_events(resp):
    """Yield each decoded JSON event from a server-sent-events response."""
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


# Keys that open an inline JSON tool call, e.g. {"name": "bash", "arguments": ...}
_TOOL_KEYS = ("name", "arguments", "parameters", "args",
              "questions")  # a bare ask_user call, see _bare_tool_call


def _tool_call_start(held):
    """Decide whether text the model is emitting may be an inline tool call.

    Returns "maybe" (too early to tell), "likely" (it opens like a tool call:
    keep holding it back until the message ends) or "no" (ordinary text, safe
    to show). Handles ```json fences and whitespace around the brace."""
    s = held.lstrip()
    if not s:
        return "maybe"
    if s[0] == "`":
        if len(s) < 3:
            return "maybe" if "```".startswith(s) else "no"
        if not s.startswith("```"):
            return "no"
        s = s[3:]
        if "json".startswith(s):
            return "maybe"
        if s.startswith("json"):
            s = s[4:]
    s = "".join(s.split())
    if not s:
        return "maybe"
    if s[0] != "{":
        return "no"
    if len(s) == 1:
        return "maybe"
    if s[1] != '"':
        return "no"
    key = s[2:]
    if '"' in key:
        return "likely" if key.split('"', 1)[0] in _TOOL_KEYS else "no"
    return "maybe" if any(k.startswith(key) for k in _TOOL_KEYS) else "no"


class _ContentStreamer:
    """Pass streamed text to `emit` as it arrives, except anything that might
    be an inline JSON tool call: that is held back until the message ends, so
    raw tool-call JSON never flashes on screen."""

    def __init__(self, emit, on_hold=None):
        self.emit = emit
        self.on_hold = on_hold  # called once when a tool call is being held back
        self.held = ""
        self.mode = "live"  # live | maybe | likely

    def feed(self, frag):
        if self.mode == "likely":
            self.held += frag
            return
        out = []
        for i, ch in enumerate(frag):
            if self.mode == "live":
                if ch in "{`":
                    self.mode, self.held = "maybe", ch
                else:
                    out.append(ch)
                continue
            self.held += ch
            state = _tool_call_start(self.held)
            if state == "no":
                out.append(self.held)
                self.mode, self.held = "live", ""
            elif state == "likely":
                self.mode = "likely"
                self.held += frag[i + 1:]
                if self.on_hold:
                    self.on_hold()
                break
        if out:
            self.emit("".join(out))

    def finish(self, discard):
        """End of message: show held-back text unless it was a tool call."""
        if self.held and not discard:
            self.emit(self.held)
        self.held, self.mode = "", "live"


class _ThinkSplitter:
    """Separates a thinking model's reasoning from its answer when it arrives
    inside the text as <think>...</think> at the start of a reply (Ollama sends
    it this way for some models). feed() returns the answer part of a fragment
    and passes reasoning to on_reason."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, on_reason=None):
        self.on_reason = on_reason
        self.mode = "start"  # start -> think -> answer, or start -> answer
        self.buf = ""

    def _reason(self, text):
        if text and self.on_reason:
            self.on_reason(text)

    def feed(self, frag):
        if self.mode == "answer":
            return frag
        self.buf += frag
        if self.mode == "start":
            s = self.buf.lstrip()
            if self.OPEN.startswith(s) and len(s) < len(self.OPEN):
                return ""  # could still become <think>
            if not s.startswith(self.OPEN):
                self.mode, out, self.buf = "answer", self.buf, ""
                return out
            self.mode, self.buf = "think", s[len(self.OPEN):]
        # inside <think>: pass reasoning on, keeping back a possible partial </think>
        end = self.buf.find(self.CLOSE)
        if end >= 0:
            self._reason(self.buf[:end])
            rest = self.buf[end + len(self.CLOSE):].lstrip("\n")
            self.mode, self.buf = "answer", ""
            return rest
        keep = 0
        for k in range(min(len(self.CLOSE) - 1, len(self.buf)), 0, -1):
            if self.CLOSE.startswith(self.buf[-k:]):
                keep = k
                break
        self._reason(self.buf[:len(self.buf) - keep])
        self.buf = self.buf[len(self.buf) - keep:]
        return ""

    def finish(self):
        """Text still held at the end of the reply."""
        out, self.buf = self.buf, ""
        if self.mode == "think":
            self._reason(out)
            return ""
        return out


class Cancel:
    """Lets another thread stop a reply in progress (the full-screen app runs
    the agent in a worker thread). trigger() also shuts the connection, so a
    reply stops even while the model is still loading or thinking."""

    def __init__(self):
        import threading
        self.event = threading.Event()
        self._resp = None

    def is_set(self):
        return self.event.is_set()

    def attach(self, resp):
        self._resp = resp

    def trigger(self):
        import socket
        self.event.set()
        resp = self._resp
        try:
            sock = resp.fp.raw._sock  # the HTTP response's socket
            sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass

    def check(self):
        if self.event.is_set():
            raise KeyboardInterrupt


def _stream_chat(url, payload, on_text=None, on_hold=None, on_progress=None, cancel=None,
                 on_reason=None, may_repeat=False):
    """Send a streaming chat request; return a non-streaming-shaped response.

    Text is passed to on_text as it arrives (held back where it may be an
    inline tool call). Structured tool-call deltas are reassembled by index.
    A thinking model's reasoning goes to on_reason, never into the answer.
    The returned dict has the same shape as a "stream": false response, with
    any inline tool calls already moved into message.tool_calls.

    A model that gets stuck repeating itself is stopped: "_looped" then says
    where ("answer", "thinking" or "call"), the text keeps the passage once,
    and no tool call is returned. "_repeated" is how many characters already
    sent to on_text were repeats. `may_repeat`: the user asked for repetition,
    so it takes much more of it."""
    import time as _time
    streamer = _ContentStreamer(on_text, on_hold) if on_text else None
    reasoning = []
    looped = None
    answer_guard = loops.Guard(patient=may_repeat)
    reason_guard = loops.Guard(patient=may_repeat)
    call_guards = {}
    stuck_thinking = []

    def keep_reason(text):
        reasoning.append(text)
        if reason_guard.feed(text):
            stuck_thinking.append(True)
        if on_reason:
            on_reason(text)
    thinker = _ThinkSplitter(keep_reason)
    content = []
    calls = {}
    stats = {"started": _time.monotonic(), "first": None, "chunks": 0,
             "usage": None, "timings": None}
    if cancel:
        cancel.check()
    provider = providers.split(payload.get("model"))[0]
    url, headers, payload = providers.route(url, payload)
    try:
        resp_cm = _open(url, payload, headers, provider) if provider else _open(url, payload)
    except RuntimeError:
        if cancel and cancel.is_set():
            raise KeyboardInterrupt
        raise
    with resp_cm as resp:
        if cancel:
            cancel.attach(resp)
        try:
            for event in _sse_events(resp):
                if cancel:
                    cancel.check()
                problem = _event_error(event)
                if problem:
                    if cancel and cancel.is_set():
                        raise KeyboardInterrupt
                    who = providers.label(provider) if provider else "the model server"
                    raise RuntimeError(f"{who} reported an error: {problem}")
                if event.get("usage"):
                    stats["usage"] = event["usage"]
                    stats["timings"] = event.get("timings")
                choices = event.get("choices") or [{}]
                if choices[0].get("finish_reason"):
                    stats["finish"] = choices[0]["finish_reason"]
                delta = choices[0].get("delta") or {}
                reason = (delta.get("reasoning") or delta.get("reasoning_content")
                          or delta.get("thinking"))
                if reason:
                    if stats["first"] is None:
                        stats["first"] = _time.monotonic()
                    stats["chunks"] += 1  # thinking tokens count towards the speed
                    keep_reason(reason)
                if delta.get("content"):
                    delta = dict(delta, content=thinker.feed(delta["content"]))
                if delta.get("content") or delta.get("tool_calls"):
                    now = _time.monotonic()
                    if stats["first"] is None:
                        stats["first"] = now
                    stats["chunks"] += 1
                    if on_progress:
                        on_progress(stats["chunks"], now - stats["first"])
                _consume_delta(delta, content, calls, streamer, on_hold)
                if stuck_thinking:
                    looped = "thinking"
                elif delta.get("content") and answer_guard.feed(delta["content"]):
                    looped = "answer"
                for i, c in calls.items():
                    guard = call_guards.setdefault(i, loops.Guard(code=True))
                    if guard.feed(c["arguments"][len(guard.text):]):
                        looped = "call"
                if looped:
                    break  # leaving the `with` closes the stream, which stops the model
        except (OSError, ValueError, http.client.HTTPException) as e:
            if cancel and cancel.is_set():
                raise KeyboardInterrupt
            raise RuntimeError(_lost(e, provider)) from e
    if looped:
        stats["ended"] = _time.monotonic()
        if cancel:
            cancel.check()
        return _stopped_response(looped, answer_guard, streamer, stats, bool(reasoning))
    tail = thinker.finish()
    if tail:
        _consume_delta({"content": tail}, content, calls, streamer, on_hold)
    stats["ended"] = _time.monotonic()
    if cancel:
        cancel.check()
    response = _finish_response(content, calls, streamer, stats)
    message = response["choices"][0]["message"]
    if not response["_calls"] and not (message.get("content") or "").strip() and reasoning:
        # A thinking model sometimes writes its tool call at the end of its
        # thinking and then replies with nothing: use that call.
        found = _calls_in_reasoning("".join(reasoning))
        if found:
            message["content"] = None
            message["tool_calls"] = [{"id": i, "type": "function",
                                      "function": {"name": n, "arguments": json.dumps(a)}}
                                     for n, a, i in found]
            response["_calls"] = found
    response["_reasoned"] = bool(reasoning)
    response["_finish"] = stats.get("finish")
    return response


def _stopped_response(looped, guard, streamer, stats, reasoned):
    """The response of a model that was stopped for repeating itself. Its tool
    calls are dropped: they're unfinished, or part of the loop."""
    text, repeated = None, 0
    if looped == "answer":
        if streamer is None:
            streamer = _ContentStreamer(lambda _: None)
            streamer.feed(guard.text)
        if streamer.mode == "likely":
            looped = "call"  # a tool call written as text
        else:
            text = guard.trimmed()
            if streamer.mode == "live":
                repeated = len(guard.text) - len(text)
            if text.count("```") % 2:
                text += "\n```"
    if streamer:
        streamer.finish(discard=True)
    return {"choices": [{"message": {"role": "assistant", "content": text}}],
            "_calls": [], "_stats": summarize_stats(stats), "_reasoned": reasoned,
            "_finish": "loop", "_looped": looped, "_repeated": repeated}


def _make_room(history, keep=4, longer_than=1200):
    """Shorten old tool output (pages, files, command output) that a long
    chat no longer needs in full, so the model has room to reply. The last
    `keep` messages are left alone. Returns the characters saved."""
    saved = 0
    for m in history[:-keep] if keep else history:
        text = m.get("content")
        if m.get("role") == "tool" and isinstance(text, str) and len(text) > longer_than \
                and not text.endswith(_SHORTENED):
            head = text[:400].rstrip()
            m["content"] = (f"{head}\n[… {len(text) - len(head):,} more characters left out "
                            f"to save room; run the tool again if you need them]" + _SHORTENED)
            saved += len(text) - len(m["content"])
    return saved


_SHORTENED = "\u200b"  # marks output already shortened


_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.S)


def _calls_in_reasoning(text):
    """Tool calls written plainly at the end of a model's thinking:
    <tool_call>{"name": ..., "arguments": ...}</tool_call>, or a tag like
    <web_search query="...">. [(name, args, id)]"""
    tail = text[-4000:]
    found = []
    for raw in _TOOL_CALL_TAG.findall(tail):
        try:
            d = json.loads(raw)
        except ValueError:
            continue
        args = d.get("arguments", d.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if isinstance(d.get("name"), str) and isinstance(args, dict):
            found.append((d["name"], args, _new_call_id()))
    if not found:
        for name, args_json in _tag_tool_calls(tail)[0]:
            found.append((name, json.loads(args_json), _new_call_id()))
    return found


def _consume_delta(delta, content, calls, streamer, on_hold):
    """Fold one streamed delta into the text and tool-call accumulators."""
    frag = delta.get("content")
    if frag:
        content.append(frag)
        if streamer:
            streamer.feed(frag)
    if delta.get("tool_calls") and on_hold:
        on_hold()
    for tc in delta.get("tool_calls") or []:
        slot = calls.setdefault(tc.get("index", len(calls)),
                                {"id": None, "name": "", "arguments": ""})
        slot["id"] = tc.get("id") or slot["id"]
        # Anything else on the call (Gemini's thought signature, ...) must go
        # back to the provider exactly as it came.
        for key, value in tc.items():
            if key not in ("index", "id", "type", "function"):
                slot.setdefault("extra", {})[key] = value
        fn = tc.get("function") or {}
        slot["name"] += fn.get("name") or ""
        args = fn.get("arguments")
        if isinstance(args, (dict, list)):
            args = json.dumps(args)
        slot["arguments"] += args or ""


def _finish_response(content, calls, streamer, stats):
    """Assemble a non-streaming-shaped response (with _calls and _stats)."""
    message = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        message["tool_calls"] = [
            {**c.get("extra", {}), "id": c["id"] or _new_call_id(), "type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
            for _, c in sorted(calls.items())
        ]
    response = {"choices": [{"message": message}]}
    found = _extract_tool_calls(response)
    if streamer:
        # Inline tool-call JSON is cleared from content by _extract_tool_calls.
        streamer.finish(discard=bool(found) and message.get("content") is None)
    response["_calls"] = found
    response["_stats"] = summarize_stats(stats)
    return response


def summarize_stats(raw):
    """Turn raw stream measurements into the numbers shown to the user.

    Uses Ollama's own timings when it sends them; otherwise estimates from
    the stream (one chunk is about one token)."""
    started, first, ended = raw.get("started"), raw.get("first"), raw.get("ended")
    usage = raw.get("usage") or {}
    timings = raw.get("timings") or {}
    out = {
        "seconds": (ended - started) if started and ended else None,
        "first_token": (first - started) if started and first else None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens") or raw.get("chunks") or 0,
        "tokens_per_second": timings.get("predicted_per_second"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "prompt_ms": timings.get("prompt_ms"),
    }
    if out["tokens_per_second"] is None and first and ended and ended > first:
        out["tokens_per_second"] = raw.get("chunks", 0) / (ended - first)
    if out["prompt_tokens"] is not None:
        out["context_tokens"] = out["prompt_tokens"] + (out["completion_tokens"] or 0)
    return out


def merge_stats(total, step):
    """Combine the stats of the model calls in one agent turn."""
    if not total:
        return dict(step)
    merged = dict(step)  # latest prompt size / speed describe the turn's end
    merged["seconds"] = (total.get("seconds") or 0) + (step.get("seconds") or 0)
    merged["completion_tokens"] = ((total.get("completion_tokens") or 0)
                                   + (step.get("completion_tokens") or 0))
    merged["first_token"] = total.get("first_token")
    return merged


_CAPS = {}


def model_capabilities(host, model):
    """What Ollama says the model can do ("tools", "thinking", "vision", ...).
    Cached; empty if unknown, and an unreachable server is asked again after
    a minute."""
    if providers.is_cloud(model):
        return providers.capabilities(model)
    key = (host, model)
    caps, when = _CAPS.get(key, (None, 0.0))
    if caps is not None or time.time() - when < 60:
        return caps or []
    try:
        req = urllib.request.Request(f"{host}/api/show", json.dumps({"model": model}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            caps = json.loads(resp.read().decode()).get("capabilities") or []
        _CAPS[key] = (list(caps), 0.0)
    except Exception:
        _CAPS[key] = (None, time.time())
    return _CAPS[key][0] or []


def reasons_natively(host, model):
    """True if the model thinks by itself, so it needn't be asked for a plan
    in <think> tags."""
    return "thinking" in model_capabilities(host, model)


def sees_images(host, model):
    """True if the model can look at images itself."""
    return "vision" in model_capabilities(host, model)


def model_runtime(host, model):
    """What Ollama reports about a loaded model: memory, GPU share, context
    window and when it unloads. None if it isn't loaded (or unreachable), and
    for cloud models."""
    if providers.is_cloud(model):
        return None
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=3) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        return None
    for m in data.get("models", []):
        if m.get("name") == model or m.get("model") == model:
            size = m.get("size") or 0
            vram = m.get("size_vram") or 0
            return {
                "size": size,
                "vram": vram,
                "gpu_share": (vram / size) if size else 0.0,
                "context_length": m.get("context_length"),
                "expires_at": m.get("expires_at"),
                "params": (m.get("details") or {}).get("parameter_size"),
                "quant": (m.get("details") or {}).get("quantization_level"),
            }
    return None


def _extract_tool_calls(response):
    """Return a list of (function_name, args_dict, call_id) from a response.

    Handles the structured `message.tool_calls` array plus Ollama's inline JSON
    tool calls in `content` (including several concatenated together)."""
    try:
        choice = response["choices"][0]
        message = choice.get("message") or {}
    except (KeyError, IndexError):
        return []

    result = []

    # Structured form.
    for tc in message.get("tool_calls") or []:
        fn = (tc.get("function") or {}).get("name")
        if not fn:
            continue
        args = (tc.get("function") or {}).get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        id_ = tc.get("id") or _new_call_id()
        result.append((fn, args, id_))

    # Inline JSON in content (Ollama quirk) — only if we found no structured calls.
    if not result and isinstance(message.get("content"), str):
        content = message["content"]
        if _FAKE_RESULT.search(content):  # made-up tool output: not real, drop it
            content = message["content"] = _FAKE_RESULT.sub("", content).strip()
        calls = _all_inline_tool_calls(content)
        prose = None
        if not calls:
            calls, prose = _tag_tool_calls(content)
        if calls:
            # Drop the tool-call JSON (or tags) from visible content.
            message["content"] = prose or None
            tcs = []
            for i, (name, args_json) in enumerate(calls):
                id_ = _new_call_id()
                try:
                    args = json.loads(args_json)
                except Exception:
                    args = {"_raw": args_json}
                result.append((name, args, id_))
                tcs.append(
                    {"id": id_, "type": "function",
                     "function": {"name": name, "arguments": args_json}}
                )
            message["tool_calls"] = tcs

    return result


# Tools a model may write as a tag, e.g. <web_search query="..."> or
# <bash>ls</bash>, and the argument a tag's text stands for.
_TAG_TOOLS = {"web_search": "query", "web_fetch": "url", "bash": "command", "read": "path",
              "ls": "path", "write": "path", "edit": "path"}
_TAG = re.compile(r"<([A-Za-z_]+)((?:\s+[A-Za-z_]+\s*=\s*(?:\"[^\"]*\"|'[^']*'))*)\s*/?>"
                  r"(?:(.*?)</\1\s*>)?", re.S)
_ATTR = re.compile(r"([A-Za-z_]+)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")


def _tag_tool_calls(text):
    """Tool calls written as tags outside code blocks: (calls, text without
    them), calls being [(name, args_json)]."""
    calls, kept = [], []
    for i, part in enumerate(re.split(r"(```.*?(?:```|$))", text or "", flags=re.S)):
        if i % 2:  # a code block: shown to the user, not a call
            kept.append(part)
            continue

        def take(m):
            name, _ = tools.canonical(m.group(1).lower(), {})
            if name not in _TAG_TOOLS:
                return m.group(0)
            args = {a.lower(): html.unescape(v if v is not None else w)
                    for a, v, w in _ATTR.findall(m.group(2) or "")}
            body = (m.group(3) or "").strip()
            if body:
                try:
                    extra = json.loads(body)
                except ValueError:
                    extra = None
                if isinstance(extra, dict):
                    args.update(extra)
                elif name == "write" and "content" not in args:
                    args["content"] = m.group(3).lstrip("\n")
                else:
                    args.setdefault(_TAG_TOOLS[name], body)
            name, args = tools.canonical(name, args)
            if not args.get(_TAG_TOOLS[name]):
                return m.group(0)
            calls.append((name, json.dumps(args)))
            return ""
        kept.append(_TAG.sub(take, part))
    return calls, "".join(kept).strip()


def _new_call_id():
    """Unique id for a tool call the model did not give one."""
    return f"call_{uuid.uuid4().hex[:12]}"


def _bare_tool_call(text):
    """Recognize a tool call written as just its arguments.

    Models sometimes print an ask_user call as {"questions": [...]} instead
    of {"name": "ask_user", "arguments": {...}}. Only that exact shape counts
    (an object holding nothing but a list of question entries), so ordinary
    JSON in an answer is still shown as text. Returns (name, args_json) or None."""
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if not isinstance(obj, dict) or set(obj) != {"questions"}:
        return None
    questions = obj["questions"]
    if not isinstance(questions, list) or not questions:
        return None
    for q in questions:
        if not (isinstance(q, dict) and isinstance(q.get("question"), str)
                and isinstance(q.get("options", []), list)):
            return None
    return "ask_user", json.dumps(obj)


def _object_ends(text, start):
    """Where the {...} starting at `start` may end: first reading it as JSON
    (braces inside strings don't count), then by counting braces alone (for
    JSON a model broke, e.g. unescaped quotes in a docstring)."""
    ends = []
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                ends.append(i)
                break
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                if i not in ends:
                    ends.append(i)
                break
    return ends


def _inline_call_at(candidate):
    """The tool call written as `candidate` ({...}), or None."""
    if not looks_like_tool_call(candidate) and '"""' in candidate:
        # Python docstrings written into JSON without escaping: \"\"\"
        repaired = candidate.replace('"""', '\\"\\"\\"')
        if looks_like_tool_call(repaired):
            candidate = repaired
    if looks_like_tool_call(candidate):
        try:
            return parse_tool_call(candidate)
        except Exception:
            return None
    return _bare_tool_call(candidate)


def _all_inline_tool_calls(text):
    """Return a list of (name, args_json) for every {...} JSON tool call in text.

    Robust to markdown fences (```json ... ```) and prose surrounding the
    JSON, which the model sometimes emits. A stray "{" in the prose doesn't
    stop the search for calls after it."""
    calls = []
    pos = text.find("{")
    while pos != -1:
        ends = _object_ends(text, pos)
        for end in ends:
            call = _inline_call_at(text[pos:end + 1])
            if call:
                calls.append(call)
                pos = end  # go on after this call
                break
        else:
            if ends:
                pos = min(ends)  # other JSON: what's inside it isn't a call either
        pos = text.find("{", pos + 1)
    return calls


DECLINED_MESSAGE = "The user declined to run this tool call. Do not retry it."


def describe_call(name, args):
    """Human-readable summary of a tool call, for the confirmation prompt."""
    def clip(text, n=400):
        text = str(text)
        return text if len(text) <= n else text[:n] + f"... ({len(text) - n} more chars)"

    if name == "bash":
        return f"run command:\n    {clip(args.get('command', ''))}"
    if name == "write":
        content = str(args.get("content", ""))
        return (f"write {len(content)} chars to {args.get('path', '')}\n"
                + "\n".join("    " + l for l in clip(content).splitlines()))
    if name == "edit":
        old = "\n".join("    - " + l for l in clip(args.get("old_text", "")).splitlines())
        new = "\n".join("    + " + l for l in clip(args.get("new_text", "")).splitlines())
        return f"edit {args.get('path', '')}\n{old}\n{new}"
    return f"{name} {json.dumps(args)}"


def _show_plain(name, args):
    y, yr = _c(YELLOW + BOLD)
    print(f"\n  {y}SuperServe wants to{yr} {describe_call(name, args)}")


def make_confirm(auto_approve=False, input_fn=None, interactive=None, show_fn=None):
    """Build a confirm(name, args) -> bool callback for agent_turn.

    Read-only tools always run. Mutating tools (bash, write, edit) need a yes
    from the user, unless auto_approve is set or they answer 'a' (allow all for
    the rest of this session). With no terminal to ask on, they are declined.
    show_fn(name, args) displays the request; input_fn(prompt) reads the answer."""
    state = {"allow_all": auto_approve}
    if interactive is None:
        interactive = sys.stdin.isatty()
    show_fn = show_fn or _show_plain
    input_fn = input_fn or (lambda prompt="": input(
        prompt or "  Allow? [y]es / [n]o / [a]lways this session: "))

    def confirm(name, args):
        if name not in tools.ASK_FIRST or state["allow_all"]:
            return True
        if not interactive:
            return False
        show_fn(name, args)
        while True:
            try:
                answer = input_fn("")
            except (EOFError, KeyboardInterrupt):
                print()
                return False
            answer = answer.strip().lower()
            if answer in ("y", "yes"):
                return True
            if answer in ("", "n", "no"):
                return False
            if answer in ("a", "always"):
                state["allow_all"] = True
                return True

    confirm.state = state
    return confirm


class _Renderer:
    """Writes the agent's streamed reply and its tool activity to stdout,
    keeping tool lines on their own lines and showing a prefix before text.

    While waiting on the model with nothing to show (loading, or a tool call
    being generated), a "⋯ thinking 5s" status line appears after a second
    and is cleared as soon as output arrives. Only on a terminal."""

    DELAY = 1.0  # seconds of silence before the status line appears

    def __init__(self, prefix="", stream=None, status=None):
        self.prefix = prefix
        self.stream = stream or sys.stdout
        self.at_line_start = True
        self.need_prefix = True  # show the prefix before each block of text
        self.wrote_text = False
        self._lock = threading.Lock()
        self._label = None       # status label while waiting, else None
        self._since = 0.0
        self._shown = None       # status text currently on screen
        self._thread = None
        if status is None:
            status = hasattr(self.stream, "isatty") and self.stream.isatty()
        self._status = status

    # -- waiting status --------------------------------------------------
    def wait(self, label="thinking"):
        """Start (or relabel) the waiting status; cleared by the next output."""
        if not self._status:
            return
        with self._lock:
            if self._label != label:
                self._since = time.monotonic()
            self._label = label
        if self._thread is None:
            self._thread = threading.Thread(target=self._tick, daemon=True)
            self._thread.start()

    def _tick(self):
        while True:
            time.sleep(0.25)
            with self._lock:
                if self._thread is None:
                    return
                if self._label is None:
                    continue
                elapsed = time.monotonic() - self._since
                if elapsed < self.DELAY:
                    continue
                if not self._shown and not self.at_line_start:
                    self.stream.write("\n")
                    self.at_line_start = True
                    self.need_prefix = True
                status = f"⋯ {self._label} {int(elapsed)}s"
                if self._shown == status:
                    continue  # unchanged; don't redraw
                d, dr = _c(DIM)
                self.stream.write(f"\r\033[K  {d}{status}{dr}")
                self.stream.flush()
                self._shown = status

    def _clear(self):
        """Erase the status line (call with the lock held)."""
        self._label = None
        if self._shown:
            self.stream.write("\r\033[K")
            self._shown = None

    # -- output ------------------------------------------------------------
    def text(self, frag):
        if not frag:
            return
        with self._lock:
            self._clear()
            if self.need_prefix:
                if not self.at_line_start:
                    self.stream.write("\n")
                self.stream.write(self.prefix)
                self.need_prefix = False
            self.stream.write(frag)
            self.stream.flush()
            self.at_line_start = frag.endswith("\n")
            self.wrote_text = True

    def line(self, text, style=None):
        with self._lock:
            self._clear()
            if not self.at_line_start:
                self.stream.write("\n")
            self.stream.write(text + "\n")
            self.stream.flush()
            self.at_line_start = True
            self.need_prefix = True

    def flush(self):
        with self._lock:
            self._clear()

    def tool_call(self, name, args):
        self.line(f"  ⚙ {name} {json.dumps(args)}")

    def tool_result(self, name, ok, output):
        pass  # the plain renderer keeps output terse

    def declined(self):
        self.line("  ✗ declined")

    def end(self):
        with self._lock:
            self._clear()
            self._thread = None  # stops the status thread
            if not self.at_line_start:
                self.stream.write("\n")
                self.at_line_start = True
            self.stream.flush()


AUTO_PREFIX = "[SuperServe] "  # marks messages SuperServe added, not the user
_ASKING = re.compile(r"^(how|what|why|where|when|which|who|is|are|does|do|explain|show|tell me|"
                     r"give me|print|list)\b|\b(show me|explain|example|don't change|"
                     r"do not change|without changing)\b", re.I)
_FILE_NAME = re.compile(r"(?<![\w/.-])([\w./~-]*[\w-]\.[A-Za-z][\w]{0,7})(?![\w/-])")


# A reply that ends by announcing what comes next, rather than having done it.
_NEXT = re.compile(r"\b(I'll|I will|I'm going to|I am going to|let me|let's|we'll|we will|"
                   r"next,? (I|we)|now,? (I|we)|here's what I'll|here are the steps|"
                   r"(following|these) steps|start by|begin|proceed)\b", re.I)
# Signs it finished: then "I'll" is just politeness.
_DONE = re.compile(r"\b(is|are) (now )?(ready|complete|done|working|set up)\b|"
                   r"\bhas been (created|added|updated|set up|completed)\b|\byou can now\b|"
                   r"\ball set\b|\bthat's it\b|\bcompleted\b|\bdone[.!]", re.I)
_CLOSING = re.compile(r"let me know|if you (need|have|want|'d like)|feel free|happy to help|"
                      r"hope (this|that|it)|enjoy", re.I)


_LOOKUP = re.compile(r"\b(search|look (it |that |this )?up|look for|check|fetch|browse|"
                     r"find out|read|run|try (using|another|a different|again|that))\b", re.I)
# "I don't have real-time information" / "I can't browse the internet".
_NO_WEB = re.compile(r"\b(don't|do not|can't|cannot|can not|am unable to|I'm unable to|"
                     r"unable to|not able to|no)\b[^.\n]{0,40}\b(real[- ]time|live data|"
                     r"current (data|information|info|weather|events|news)|up[- ]to[- ]date|"
                     r"(access|connect)(ion)? to the (internet|web)|brows(e|ing) the (internet|web)|"
                     r"internet access|web access)", re.I)
# "Would you like me to read more from the first result?"
_OFFER = re.compile(r"\b(would you like|do you want|shall I|should I)\b( me)?( to)?[^?\n]{0,40}"
                    r"\b(read|search|look|fetch|check|find|open|browse)\b", re.I)
_FILE_WORK = re.compile(r"\b(file|edit|write|create|fix|add|update|change|install|test)\b", re.I)
# An API key the model made up: running the command can only fail.
_FAKE_KEY = re.compile(r"\b(YOUR|your)[_-]?(API|api)?[_-]?(KEY|key|TOKEN|token)\b|"
                       r"<(api[_ -]?key|token|your[^>]*)>|\b(api_?key|appid|token)=(x{3,}|\.\.\.)",
                       re.I)
# Tool results a model sometimes writes into its own reply.
_FAKE_RESULT = re.compile(r"<(tool_response|tool_result|tool_output|function_results?)>"
                          r".*?(?:</\1>|$)", re.S | re.I)


def _announces_next_step(reply):
    """True if a reply stops at a plan or at "Let's begin." instead of doing it."""
    text = re.sub(r"```.*?(?:```|$)", " ", reply or "", flags=re.S)
    sentences = [x for x in re.split(r"(?<=[.!:])\s+|\n+", text) if x.strip()]
    sentences = [x for x in sentences if not _CLOSING.search(x)]
    if not sentences:
        return False
    tail = " ".join(sentences[-2:])
    return bool(_NEXT.search(" ".join(sentences))) and not _DONE.search(tail)


def _looked_up_this_turn(history):
    """True if web_search or web_fetch ran since the user's last message."""
    for m in reversed(history):
        if m.get("role") == "user" and not str(m.get("content", "")).startswith(AUTO_PREFIX):
            return False
        for tc in m.get("tool_calls") or []:
            if (tc.get("function") or {}).get("name") in ("web_search", "web_fetch"):
                return True
    return False


def _unfinished_change(reply, history, second=False):
    """What to tell the model when it stopped before the user's request was
    carried out, or None. Small models often stop at "Sure, I'll add an
    animation.", at a list of steps, at "Let's begin.", or after one step of
    several; or they show part of a file instead of changing it. A reply that
    asks the user something, or a request that was a question, is left
    alone. `second` is for a model that made no progress after the first."""
    text = (reply or "").strip()
    prose = re.sub(r"```.*?(?:```|$)", " ", text, flags=re.S)
    if text and tools.web_enabled():
        if _NO_WEB.search(prose):
            return ("You can look this up: you have web_search and web_fetch. Call "
                    "web_search now (put the year in the search for recent events), then "
                    "answer from the results.")
        if _OFFER.search(prose) and _looked_up_this_turn(history):
            return ("Don't ask whether to look further: do it now (web_fetch a result's "
                    "url, or web_search with other words), then answer. If a result already "
                    "has the answer, just give it.")
    if not text or "?" in prose:
        return None
    users = [m for m in history if m.get("role") == "user"
             and not str(m.get("content", "")).startswith(AUTO_PREFIX)]
    asked = str(users[-1].get("content", "")).strip() if users else ""
    if not asked:
        return None
    if _announces_next_step(text) and _LOOKUP.search(text) and not _FILE_WORK.search(text):
        return ("You said you'd look it up, but didn't call the tool. Do it now in this "
                "reply: call web_fetch with the page's url, or web_search, then answer.")
    if _ASKING.search(asked):
        return None  # a question: answering it is enough
    target = _pasted_instead_of_editing(text, history)
    if second:
        shown = ""
        if target:
            try:
                with open(os.path.expanduser(target), encoding="utf-8") as f:
                    current = f.read()
                if len(current) < 12000:
                    shown = f"\n\n{target} currently contains:\n```\n{current}```"
            except (OSError, UnicodeDecodeError):
                pass
        return ("You still haven't done the next step. Your next reply must do it: a tool "
                "call (write, edit or bash), or a file's complete contents in a code block "
                "with its path on the line just above it. No plans or explanations." + shown)
    if target:
        return (f"The code you showed for {target} is only part of the file, so it can't "
                "be saved as it is. Change the file now: use the edit tool, or reply with "
                f"the complete new contents of {target} in one code block with its path on "
                "the line just above it. Then carry on with the task.")
    if _announces_next_step(text):
        return ("Keep going: do the next step now with the tools (or give a file's "
                "complete contents in a code block with its path on the line just above "
                "it). Don't stop to describe the plan or wait for a go-ahead; carry on "
                "step by step until the whole task is done, then say briefly what you did.")
    return None


_SHELL_LANGS = {"sh", "bash", "shell", "console", "zsh", "terminal", "shell-session"}
_LANG_EXT = {
    "html": ("html", "htm"), "css": ("css",), "scss": ("scss",), "javascript": ("js", "mjs", "cjs"),
    "js": ("js", "mjs", "cjs"), "jsx": ("jsx", "js"), "typescript": ("ts",), "ts": ("ts",),
    "tsx": ("tsx",), "python": ("py",), "py": ("py",), "json": ("json",), "yaml": ("yml", "yaml"),
    "yml": ("yml", "yaml"), "toml": ("toml",), "markdown": ("md",), "md": ("md",),
    "java": ("java",), "c": ("c", "h"), "cpp": ("cpp", "cc", "hpp", "h"), "go": ("go",),
    "rust": ("rs",), "rs": ("rs",), "ruby": ("rb",), "php": ("php",), "vue": ("vue",),
    "svelte": ("svelte",), "sql": ("sql",), "xml": ("xml",), "lua": ("lua",),
}
# Commands that keep running (servers, watchers): never started from a reply.
_LONG_RUNNING = re.compile(r"\b(serve|start|dev|watch|nodemon|http\.server|runserver|"
                           r"flask run|uvicorn|live-server|tail -f|vite)\b(?!-)", re.I)
# A usage example rather than a command: `node app.js <number1> <number2>`.
_PLACEHOLDER = re.compile(r"<[A-Za-z_][\w -]*>|\b(YOUR|your)[_-][\w-]+|\.\.\.")
# Lines that stand for code left out: the block isn't the whole file.
_ELIDED = re.compile(r"^\s*(\.\.\.|…|(//|#|<!--|/\*|\{/\*)\s*(\.\.\.|…|rest of|existing|"
                     r"other |previous|same as|unchanged|your )).*$", re.I | re.M)
_COMMENT_NAME = re.compile(r"^\s*(?://|#|<!--|/\*)\s*(?:file:?\s*)?([\w./~-]+\.[A-Za-z]\w{0,7})"
                           r"\s*(?:-->|\*/)?\s*$")


def _known_paths(history):
    """Paths the conversation's tool calls used, most recent first."""
    found = []
    for m in reversed(history):
        for tc in m.get("tool_calls") or []:
            try:
                args = json.loads((tc.get("function") or {}).get("arguments") or "{}")
            except ValueError:
                continue
            path = args.get("path") if isinstance(args, dict) else None
            if isinstance(path, str) and path and path not in found:
                found.append(path)
    return found


def _resolve_name(name, history):
    """Where a file named in a reply lives: an absolute or ~ path as is, a
    file the chat already used whose path ends with the name, one that exists
    here, or else a new file next to the files the chat has been working on."""
    name = name.strip("`*'\"")
    path = os.path.expanduser(name)
    if os.path.isabs(path):
        return path
    known = [os.path.expanduser(p) for p in _known_paths(history)]
    for k in known:
        if k == name or k.endswith(os.sep + name):
            return k if os.path.isabs(k) else os.path.abspath(k)
    if os.path.exists(path):
        return os.path.abspath(path)
    for k in known:  # a new file in the project the chat is working on
        folder = os.path.dirname(os.path.abspath(k))
        if os.path.isdir(folder):
            return os.path.join(folder, name)
    return os.path.abspath(path)


def _pseudo_tool_call(command):
    """A tool call written as a shell command, which small models do:
    `write --path a.js --content "..."` or `edit --path a --old_text ... --new_text ...`.
    Returns (name, args) or None."""
    import shlex
    first = command.lstrip().split(None, 1)[0] if command.strip() else ""
    name, _ = tools.canonical(first, {})
    if name not in ("write", "edit", "read", "ls") or "--" not in command:
        return None
    try:
        words = shlex.split(command, posix=True)
    except ValueError:
        return None
    args, key = {}, None
    for w in words[1:]:
        if w.startswith("--"):
            key, _, value = w[2:].partition("=")
            key = key.replace("-", "_")
            args[key] = value
            if value:
                key = None
        elif key is not None:
            args[key] = w
            key = None
    name, args = tools.canonical(name, args)
    for k in ("content", "old_text", "new_text"):
        if isinstance(args.get(k), str) and args[k].startswith("\n"):
            args[k] = args[k][1:]  # the quote was followed by a line break
    if not args.get("path") or (name == "write" and "content" not in args) \
            or (name == "edit" and "old_text" not in args):
        return None
    args["path"] = os.path.expanduser(args["path"])
    return name, args


def _actions_in_reply(reply, history, done=()):
    """What a reply shows that should have been tool calls, as (actions,
    partial): actions are ("write", args) for complete files and ("bash",
    args) for commands, in order; partial lists files the reply shows only
    part of. Small models write a file or command in a code block far more
    reliably than as a tool call, so SuperServe carries these out itself
    (with the user's approval, like any tool call)."""
    users = [m for m in history if m.get("role") == "user"
             and not str(m.get("content", "")).startswith(AUTO_PREFIX)]
    asked = str(users[-1].get("content", "")).strip() if users else ""
    text = reply or ""
    if not asked or _ASKING.search(asked) \
            or "?" in re.sub(r"```.*?(?:```|$)", " ", text, flags=re.S):
        return [], []
    actions, partial, seen_cmds, seen_paths = [], [], set(), set()
    pos = 0
    for m in re.finditer(r"```([^\n`]*)\n(.*?)```", text, re.S):
        before = text[pos:m.start()]
        pos = m.end()
        lang = m.group(1).strip().lower().split(" ")[0] if m.group(1).strip() else ""
        code = m.group(2)
        if not code.strip() or lang == "diff":
            continue
        if lang in _SHELL_LANGS or (not lang and code.lstrip().startswith("$ ")):
            lines = [re.sub(r"^\s*\$\s+", "", ln) for ln in code.splitlines()]
            lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
            command = "\n".join(lines)
            pseudo = _pseudo_tool_call(command)
            if pseudo:
                actions.append(pseudo)
                continue
            if command and command not in seen_cmds and command not in done \
                    and not _LONG_RUNNING.search(command) and not _PLACEHOLDER.search(command):
                seen_cmds.add(command)
                actions.append(("bash", {"command": command}))
            continue
        # A file: named in a comment on its first line, or just before the block.
        first, _, rest = code.partition("\n")
        named = _COMMENT_NAME.match(first)
        lead_text = [ln for ln in before.strip().splitlines() if ln.strip()][-2:]
        if named:
            names, code = [named.group(1)], rest
        else:
            names = _FILE_NAME.findall(" ".join(lead_text))
        exts = _LANG_EXT.get(lang)
        if exts:
            names = [n for n in names if n.lower().rsplit(".", 1)[-1] in exts]
        if not names:
            continue
        path = _resolve_name(names[-1], history)
        if path in seen_paths or _ELIDED.search(code):
            if _ELIDED.search(code):
                partial.append(names[-1])
            continue
        content = code if code.endswith("\n") else code + "\n"
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    old = f.read()
            except (OSError, UnicodeDecodeError):
                continue
            if old == content:
                continue
            # Only a new version of the whole file replaces it: it must keep most
            # of what's there. Anything else is a part to add (an edit's job).
            before = [ln.strip() for ln in old.splitlines() if len(ln.strip()) > 3]
            after = {ln.strip() for ln in content.splitlines()}
            kept = sum(1 for ln in before if ln in after)
            looks_cut = ("</html>" in old.lower() and "</html>" not in content.lower())
            adding = re.search(r"\b(add|append|insert|include)\b.{0,40}\b(this|these|following)\b|"
                               r"\b(add|append) (it|them|this) to\b", " ".join(lead_text), re.I)
            if (before and kept < len(before) * 0.6) or looks_cut or adding:
                partial.append(names[-1])
                continue
        seen_paths.add(path)
        actions.append(("write", {"path": path, "content": content}))
    return actions, partial


def _pasted_instead_of_editing(reply, history):
    """The file a reply shows new code for when the user asked for a change,
    or None."""
    return _project_file(reply, history, need_code=True)


def _project_file(reply, history, need_code):
    """An existing file the user's change request is about, or None: one named
    in the request or the reply, or one the chat has been editing. None when
    the user asked a question or to see code, or (with need_code) when the
    reply has no real code block."""
    blocks = re.findall(r"```[^\n]*\n(.*?)(?:```|$)", reply or "", re.S)
    if need_code and not any(b.count("\n") >= 3 for b in blocks):
        return None
    users = [m for m in history if m.get("role") == "user"
             and not str(m.get("content", "")).startswith(AUTO_PREFIX)]
    asked = str(users[-1].get("content", "")).strip() if users else ""
    if not asked or _ASKING.search(asked):
        return None
    outside = re.sub(r"```.*?(?:```|$)", " ", reply, flags=re.S)
    for name in _FILE_NAME.findall(asked + " " + outside):
        path = os.path.expanduser(name.strip("`*'\""))
        if os.path.isfile(path):
            return name
    for m in reversed(history):  # or a file it has been working on
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") in ("edit", "write"):
                try:
                    path = json.loads(fn.get("arguments") or "{}").get("path")
                except (ValueError, AttributeError):
                    path = None
                if path and os.path.isfile(os.path.expanduser(path)):
                    return path
    return None


SPINNING_UP = "spinning up"  # the wait while a model is loaded into memory


def _cold(host, model):
    """Whether a local model isn't in memory yet, so the first reply waits for
    it to load."""
    return (memory.is_local(host) and not providers.is_cloud(model)
            and model_runtime(host, model) is None)


_warned_big = set()  # models the user was told are too big: the next try goes ahead


def agent_turn(*args, max_steps=MAX_AGENT_TURNS, tool_limits=None, **kwargs):
    """Run one full agent cycle (see _agent_turn). `max_steps` caps the tool
    steps (None: no cap); `tool_limits` ({"timeout", "output"}) replaces the
    command limits for this turn's tools.

    A local model too big for this computer's memory raises RuntimeError the
    first time (sending again goes ahead). While a local model works, memory
    is watched: if it runs out, the model is force-stopped and RuntimeError
    says so, rather than letting the computer freeze."""
    call = _TURN_SIGNATURE.bind(*args, max_steps=max_steps, **kwargs).arguments
    host, model = call["host"], call["model"]
    local = memory.is_local(host) and not providers.is_cloud(model)
    if local:
        warning = memory.too_big(host, model)
        if warning and (host, model) not in _warned_big:
            _warned_big.add((host, model))
            raise RuntimeError(warning)
    if call.get("cancel") is None:
        call["cancel"] = Cancel()  # so the watchdog can stop the reply
    cancel = call["cancel"]

    def out_of_memory():
        cancel.trigger()
        memory.force_stop(host)
    watchdog = memory.Watchdog(out_of_memory).start() if local else None
    token = tools.LIMITS.set(tool_limits) if tool_limits is not None else None
    try:
        return _agent_turn(**call)
    except (KeyboardInterrupt, RuntimeError, OSError):
        if watchdog is not None and watchdog.fired:
            raise RuntimeError(
                "your computer was running out of memory, so SuperServe force-stopped "
                f"{model} and unloaded it. Try a smaller model (/model)") from None
        raise
    finally:
        if watchdog is not None:
            watchdog.stop()
        if token is not None:
            tools.LIMITS.reset(token)


def force_stop_command(host, say):
    """/forcestop: stop every local model now and free its memory."""
    say(memory.describe(memory.force_stop(host)))


def _agent_turn(host, model, history, confirm=None, out=None, cancel=None, stats=None,
                ask=None, allowed_tools=None, delegate=None, guard=None, max_tokens=None,
                seen_paths=(), nudge_edits=False, max_steps=MAX_AGENT_TURNS):
    """Run one full agent cycle: model -> (tool loop) -> final text.

    Streams the model's text to `out` (a _Renderer) as it is generated, and
    reports tool calls there too. Appends assistant tool-call + tool-result
    message pairs to `history`, then returns the final assistant text (or
    None if capping out). `confirm` is called as confirm(name, args) before
    each tool runs; if it returns False the tool is skipped and the model is
    told the user declined. With no confirm callback every tool runs.

    `cancel` (a Cancel) lets another thread stop the turn: it then raises
    KeyboardInterrupt, like Ctrl+C. If `stats` (a dict) is given it is filled
    with the turn's timing, speed and token counts; a renderer with a
    stats(dict) method is sent them after each model call, and one with
    progress(tokens, seconds) gets live updates while the model writes.

    `ask(questions)` puts ask_user questions to the user and returns one
    {"selected": [...], "own": str} per question, or None if they closed the
    questions. Without it the model is told it can't ask right now.

    `allowed_tools` (names) limits which tools the model gets and may use.
    `delegate`, when given, offers the accelgen tool: it is an object with
    definition() and run(args, out, cancel) -> (ok, output).

    `guard(name, args)` may return an error text to refuse a call before it
    runs (helpers use it to stop blind overwrites). `max_tokens` caps each
    reply, so a model stuck repeating itself can't run on forever.
    `seen_paths` are files whose contents the model has already been shown.
    With `nudge_edits` (the main chat), files and commands a reply only shows
    are carried out (with approval), and a model that stops before the task
    is done is told to carry on, until it finishes or the user stops it."""
    seen = {_path_key(p) for p in seen_paths}
    extra = [delegate.definition()] if delegate is not None else []
    known = {d["function"]["name"] for d in tools.get_tool_definitions() + extra}
    if allowed_tools is not None:
        known &= set(allowed_tools)
    on_text = out.text if out else None
    on_hold = (lambda: out.wait("preparing a tool call")) if out else None
    on_progress = getattr(out, "progress", None)
    on_reason = getattr(out, "reasoning", None)
    on_stats = getattr(out, "stats", None)
    say = out.line if out else (lambda text: print(text, flush=True))
    turn = {}
    asked_in_text = False
    nudged = 0   # times it was told to carry on
    empty = 0    # empty replies (thinking only) it was asked to redo
    cut_off = False  # a reply was cut off by a full context window
    capped = 0  # replies cut off by max_tokens it was asked to carry on
    stalled = 0  # of those, in a row without it doing anything
    applied = 0  # replies whose code blocks and commands SuperServe carried out
    ran = set()  # commands carried out from replies: never twice in a turn
    changed = set()  # files changed this turn, checked when the model says it's done
    checks, reported = 0, set()
    stuck = 0  # times it was stopped for repeating itself
    request = next((m.get("content") for m in reversed(history) if m.get("role") == "user"
                    and not str(m.get("content")).startswith(AUTO_PREFIX)), "")
    may_repeat = loops.asked_to_repeat(request)
    sees = False
    if any(m.get("references") for m in history):
        from . import references
        sees = sees_images(host, model)
        references.prepare(history, host, sees, out, cancel)
    first_wait = SPINNING_UP if out and _cold(host, model) else "thinking"
    for _ in (itertools.count() if max_steps is None else range(max_steps)):
        if out:
            out.wait(first_wait)
            first_wait = "thinking"  # loaded after the first reply
        response = _stream_chat(f"{host}/v1/chat/completions",
                                _make_request(model, history, True, allowed=known, extra=extra,
                                              max_tokens=max_tokens, sees_images=sees),
                                on_text, on_hold, on_progress, cancel, on_reason,
                                may_repeat)
        turn = merge_stats(turn, response.get("_stats") or {})
        if stats is not None:
            stats.clear()
            stats.update(turn)
        if on_stats:
            on_stats(turn)
        calls = response["_calls"]
        if response.get("_looped"):
            # The repeats stay out of the history: seeing them would set it
            # off again. Files and commands in a looping reply are not used.
            content = response["choices"][0]["message"].get("content") or ""
            if content:
                history.append({"role": "assistant", "content": content})
                if out:
                    if response["_repeated"] and hasattr(out, "drop_tail"):
                        out.drop_tail(response["_repeated"])
                    out.line("the model got stuck repeating itself, so it was stopped. "
                             "Say \"continue\" if the answer isn't complete", "dim")
                return content
            stuck += 1
            if out:
                out.line("the model got stuck repeating itself, so it was stopped"
                         + (": trying again" if stuck < 3 else ""), "dim")
            if stuck >= 3:
                return ""
            what = ("thinking" if response["_looped"] == "thinking"
                    else "tool call, which was not run,")
            history.append({"role": "user", "content": AUTO_PREFIX + (
                f"Your last {what} got stuck repeating the same text and was stopped. "
                "Carry on without repeating yourself: make the tool call you need, or "
                "give your answer.")})
            continue
        if response.get("_finish") == "length" and max_tokens and not calls:
            # It hit its own length cap (helpers have one) mid-reply.
            content = response["choices"][0]["message"].get("content") or ""
            if content:
                history.append({"role": "assistant", "content": content})
            capped += 1
            if capped <= 2:
                history.append({"role": "user", "content": AUTO_PREFIX + (
                    f"Your reply reached its length limit ({max_tokens} tokens) and was cut "
                    "off. Carry on from where it stopped, more briefly. Write a long file in "
                    "parts: a short write first, then edits that add the rest.")})
                if out:
                    out.line("the reply hit its length limit: asking it to carry on", "dim")
                continue
            if out:
                out.line("the reply was cut off at its length limit", "dim")
            return content + "\n\n(cut off: the reply reached its length limit)"
        if response.get("_finish") == "length" and not max_tokens and not cut_off:
            # The conversation filled the context window mid-reply.
            cut_off = True
            saved = _make_room(history)
            if out:
                out.line("the conversation filled the model's context window, so the reply "
                         "was cut off" + (": made room, trying again" if saved else
                                          ". Start a new chat (Ctrl+L) to go on"), "dim")
            if saved:
                continue
            content = response["choices"][0]["message"].get("content") or ""
            if content:
                history.append({"role": "assistant", "content": content})
            return content
        if not calls:
            content = response["choices"][0]["message"].get("content") or ""
            if not content.strip() and (response.get("_reasoned") or nudged):
                # It thought (or was told to carry on) and then said nothing.
                if empty < 2:
                    empty += 1
                    history.append({"role": "user", "content": AUTO_PREFIX + (
                        "Your last reply was empty: you only thought. Reply now: make "
                        "the tool call you planned, or give your answer.")})
                    if out:
                        out.line("↻ the reply was empty: asking again", "dim")
                    continue
                if out:
                    out.line("the model stopped without replying", "dim")
                return ""
            # Questions written out as text instead of an ask_user call: ask
            # them properly (once per turn), then let the model carry on.
            found = (tools.questions_in_text(content)
                     if ask and "ask_user" in known and not asked_in_text else None)
            if found:
                asked_in_text = True
                intro, qargs = found
                if out:
                    out.tool_call("ask_user", qargs)
                history.append({"role": "assistant", "content": intro or None, "tool_calls": [
                    {"id": "text_questions", "type": "function",
                     "function": {"name": "ask_user", "arguments": json.dumps(qargs)}}]})
                ok, output = _ask_user(qargs, ask, out)
                history.append({"role": "tool", "tool_call_id": "text_questions",
                                "content": output})
                continue
            # No tool call: this is the final answer. Append assistant message.
            history.append({"role": "assistant", "content": content})
            if nudge_edits and applied < 4 and {"bash", "write"} <= known:
                actions, _partial = _actions_in_reply(content, history, ran)
                if actions:
                    applied += 1
                    ran.update(a["command"] for n, a in actions if n == "bash")
                    changed |= _carry_out(actions, history, confirm, out, cancel)
                    stalled = 0
                    continue
            reminder = (_unfinished_change(content, history, second=stalled > 0)
                        if nudge_edits and stalled < 2 and nudged < 8
                        and {"edit", "write"} <= known else None)
            if reminder:
                nudged += 1
                stalled += 1
                history.append({"role": "user", "content": AUTO_PREFIX + reminder})
                if out:
                    out.line("↻ carrying on with the task", "dim")
                continue
            if nudge_edits and changed and checks < 2:
                found = [p for p in _check_changes(changed) if p not in reported]
                if found:
                    checks += 1
                    reported.update(found)
                    history.append({"role": "user", "content": AUTO_PREFIX + (
                        "Checking the files you changed found problems:\n- " + "\n- ".join(found)
                        + "\nFix them now, then say briefly what you did.")})
                    if out:
                        out.line(f"↻ checking the changes: {len(found)} problem"
                                 f"{'s' * (len(found) != 1)} to fix", "dim")
                        for p in found:
                            out.line(f"   · {p}", "dim")
                    continue
            return content

        # Execute all tool calls found in this response, in order. The reply's
        # calls go into the history together, before their results, with
        # whatever the provider attached to them (some insist on both).
        stalled = 0  # it's doing things
        read_now = set()  # files read in this same response
        sent = {tc.get("id"): tc for tc in
                response["choices"][0]["message"].get("tool_calls") or []}
        history.append({"role": "assistant", "content": None, "tool_calls": [
            {**{k: v for k, v in sent.get(call_id, {}).items() if k != "function"},
             "id": call_id, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
            for name, args, call_id in calls]})
        for name, args, call_id in calls:
            if name not in known:
                name, args = tools.canonical(name, args)  # "run" -> bash, etc.
            path = _path_key(args.get("path")) if isinstance(args, dict) else None
            if out:
                out.tool_call(name, args)
            else:
                say(f"  ⚙ {name} {json.dumps(args)}")
            if cancel:
                cancel.check()
            if name not in known:
                output = (f"Error: the {name} tool isn't available here. "
                          f"Available tools: {', '.join(sorted(known)) or 'none'}.")
                if out:
                    out.tool_result(name, False, output)
                history.append({"role": "tool", "tool_call_id": call_id, "content": output})
                continue
            if name == "ask_user":
                ok, output = _ask_user(args, ask, out)
                history.append({"role": "tool", "tool_call_id": call_id, "content": output})
                continue
            if name == "read" and path:
                read_now.add(path)
            refusal = guard(name, args) if guard else None
            if not refusal and name in ("edit", "write") and path in read_now \
                    and path not in seen:
                # Sent together with a read of the same file, so written before
                # the model saw what's in it: models then edit imagined text.
                refusal = (f"Not applied: you sent this {name} in the same reply as the "
                           f"read of {args.get('path')}, before seeing what the file "
                           "contains. Look at the file contents above, then send the "
                           f"{name} again based on them.")
            if refusal:
                if out:
                    out.tool_result(name, False, refusal)
                history.append({"role": "tool", "tool_call_id": call_id, "content": refusal})
                continue
            if delegate is not None and name == delegate.name:
                if out:
                    out.wait("helpers working")
                ok, output = delegate.run(args, out, cancel)
                if out:
                    out.tool_result(name, ok, output)
                history.append({"role": "tool", "tool_call_id": call_id, "content": output})
                continue
            if name == "web_search":
                asked = next((m.get("content") for m in reversed(history)
                              if m.get("role") == "user"
                              and not str(m.get("content")).startswith(AUTO_PREFIX)), "")
                from . import web
                query = web.weather_query(args.get("query"), asked)
                if query != args.get("query"):
                    args = dict(args, query=query)
            fake_key = name == "bash" and _FAKE_KEY.search(str(args.get("command", "")))
            if fake_key:
                output = (f"Error: not run: {fake_key.group(0)!r} is a placeholder, not a real "
                          "key. Use something that needs no key (web_search has weather), or "
                          "ask the user for a key.")
                if out:
                    out.tool_result(name, False, output)
                history.append({"role": "tool", "tool_call_id": call_id, "content": output})
                continue
            if name == "web_fetch" and not _url_known(args.get("url"), history):
                # A page neither the user nor a search result mentioned: ask first.
                asking = ("open_url", {"url": str(args.get("url", ""))})
            else:
                asking = (name, args)
            if confirm is None or confirm(*asking):
                if cancel:
                    cancel.check()
                if out:
                    out.wait(f"running {name}")
                ok, output = _run_tool(host, name, args, cancel)
                if out:
                    out.tool_result(name, ok, output)
            else:
                if out:
                    out.declined()
                else:
                    say("  ✗ declined")
                output = DECLINED_MESSAGE
            history.append({"role": "tool", "tool_call_id": call_id, "content": output})
            if name in ("edit", "write") and path:
                seen.add(path)  # it knows what it wrote
                if output != DECLINED_MESSAGE and _succeeded(output):
                    changed.add(os.path.abspath(os.path.expanduser(args["path"])))
        seen |= read_now
    return None  # hit the turn cap



_TURN_SIGNATURE = inspect.signature(_agent_turn)  # what agent_turn() accepts

def _path_key(path):
    if not path:
        return None
    import os
    return os.path.abspath(os.path.expanduser(str(path)))


def installed_models(host=DEFAULT_HOST):
    """Model tags the Ollama server has downloaded ([] if unreachable)."""
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode())
        return sorted(m.get("name", "") for m in data.get("models", []))
    except Exception:
        return []


class ChatSession:
    """State for one interactive chat: model, history, approvals, and the
    id it is saved under."""

    def __init__(self, model, host=DEFAULT_HOST, auto_approve=False, system=None,
                 confirm=None, cwd=None, ask=None, profile=None):
        import os
        from . import accel, config
        self.ask = ask
        self.profile = profile or config.get("accel")
        if self.profile not in accel.PROFILES:
            self.profile = "regular"
        self.project_agents = False  # load .superserve/agents only when asked (/accel project)
        self._model = model
        self.host = host
        self.cwd = cwd or os.getcwd()
        # With our own prompt, the plan-as-thinking line follows the model:
        # added for models that don't reason by themselves (see sync_system).
        self._own_system = system is None
        if system is None:
            from . import config
            try:
                self._think = bool(config.get("think"))
            except Exception:
                self._think = False
            system = build_system(cwd=self.cwd)
        self.system = system
        self.confirm = confirm or make_confirm(auto_approve)
        self.history = []
        self.references = []  # images waiting to go with the next message
        self.unlimited = False  # /limits off: no step cap or command timeout
        self.id = None
        self.reset()

    def reset(self):
        from . import config
        self.history[:] = [{"role": "system", "content": self.system}] if self.system else []
        self.id = config.new_session_id()
        self.unlimited = False  # a fresh conversation gets the normal limits
        self.sync_system()

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, name):
        self._model = name
        self.sync_system()  # a thinking model doesn't need the plan prompt

    def sync_system(self):
        """Keep the system prompt in step with the profile (the note about
        helpers) and the model (the plan-as-thinking line)."""
        from . import accel
        if not self.history or self.history[0].get("role") != "system" or not self.system:
            return
        text = self.system
        if self._own_system and self._think and not reasons_natively(self.host, self.model):
            text += THINK_PROMPT
        if accel.is_active(self.profile):
            prof = accel.profile(self.profile)
            text += (
                " Accelerated generation is on: the accelgen tool hands work to helper "
                f"agents on a fast model, {prof['parallel']} at a time. Use it when a task "
                "splits into independent parts (several files or modules), to explore an "
                "unfamiliar codebase before changing it, or to review a change; give each "
                "helper a complete, self-contained task, since helpers don't see this "
                "conversation. Do small, quick things yourself. After helpers finish, "
                "check their results and tell the user what was done.")
        self.history[0]["content"] = text

    def set_profile(self, name):
        from . import accel
        if name not in accel.PROFILES:
            raise ValueError(name)
        self.profile = name
        self.sync_system()

    def load(self, record):
        """Continue a saved session (its system prompt is rebuilt for here)."""
        from . import accel
        self.reset()
        self.history.extend(record.get("messages", []))
        self.id = record["id"]
        self.unlimited = bool(record.get("unlimited"))
        if record.get("accel") in accel.PROFILES:
            self.profile = record["accel"]
        self.sync_system()

    def add_reference(self, path=None):
        """Add an image from the clipboard (or a file) to the next message.
        Returns the reference; raises references.RefError if there's none."""
        from . import references
        path = path.strip().strip("'\"") if path else None
        if path and not os.path.isabs(os.path.expanduser(path)):
            path = os.path.join(self.cwd, path)
        ref = references.from_file(path) if path else references.from_clipboard()
        if any(r["path"] == ref["path"] for r in self.references):
            raise references.RefError("that image is already a reference for your next message")
        self.references.append(ref)
        return ref

    # With the limits off, command output is still trimmed to what fits in
    # about half the context window (at ~3 characters a token), so one huge
    # output can't push the conversation out of the model's memory.
    UNLIMITED_OUTPUT = 200_000  # chars, when the window isn't known (cloud)

    def output_limit(self):
        runtime = model_runtime(self.host, self.model)
        window = (runtime or {}).get("context_length")
        if window:
            return max(tools.MAX_COMMAND_OUTPUT, window * 3 // 2)
        return self.UNLIMITED_OUTPUT

    def turn_limits(self):
        """agent_turn's limit arguments for this chat."""
        if not self.unlimited:
            return {}
        return {"max_steps": None,
                "tool_limits": {"timeout": None, "output": self.output_limit()}}

    def user_message(self, text):
        """The user's message, with the references waiting for it."""
        message = {"role": "user", "content": text}
        if self.references:
            message["references"], self.references = self.references, []
        return message

    def save(self):
        from . import config
        try:
            config.save_session(self.id, self.model, self.cwd, self.history,
                                extra={"accel": self.profile,
                                       **({"unlimited": True} if self.unlimited else {})})
        except OSError:
            pass  # saving is best-effort; never break the chat over it

    @property
    def delegate(self):
        """The accelgen tool for agent_turn, or None when helpers are off."""
        from . import accel
        if not accel.is_active(self.profile):
            return None
        return _Delegate(self)

    @property
    def auto_approve(self):
        return bool(getattr(self.confirm, "state", {}).get("allow_all"))


class _Delegate:
    """Offers the accelgen tool to agent_turn for one chat session."""

    def __init__(self, session):
        from . import accel
        self.session = session
        self.name = accel.TOOL_NAME

    def definition(self):
        from . import accel
        return accel.tool_definition(
            self.session.profile,
            accel.discover_agents(self.session.cwd, self.session.project_agents))

    def run(self, args, out, cancel):
        from . import accel
        return accel.run_tool(args, self.session, out, cancel)


def _out(text=""):
    """Print chat-command output (rich when available)."""
    try:
        from .ui import console
        console.print(text)
    except ImportError:
        print(text)


def _handle_slash(cmd, session, say=None):
    """Handle a /command in the chat. Output goes to say(renderable_or_markup)
    (the terminal by default). Raises SystemExit for /exit."""
    say = say or _out
    parts = cmd.split()
    c, rest = parts[0].lower(), parts[1:]
    if c in ("/exit", "/quit", "/bye"):
        raise SystemExit(0)
    if c == "/help":
        try:
            from . import ui
            say(ui.help_renderable())
        except ImportError:
            print("  /help /model [name] /auto /clear /sessions /resume <id> /exit")
        return
    if c == "/clear":
        session.save()
        session.reset()
        say("  [dim]started a fresh conversation[/]")
        return
    if c == "/model":
        if not rest:
            models = installed_models(session.host)
            say(f"  model: [bold]{session.model}[/]")
            if models:
                say("  [dim]installed:[/] " + ", ".join(models))
            cloud = [p for p in providers.known() if providers.usable(p)]
            if cloud:
                say("  [dim]providers ready:[/] " + ", ".join(f"{p}/…" for p in cloud))
            say("  [dim]switch with /model <name>, or /model openai/gpt-5 for a cloud "
                "model (superserve keys set openai)[/]")
            return
        name = rest[0]
        if providers.is_cloud(name):
            try:
                providers.check(name)
            except providers.KeyMissing as e:
                say(f"  [red]{e}[/]")
                return
            session.model = name
            say(f"  switched to [bold]{name}[/] (cloud) for this chat "
                f"[dim](make it the default with: superserve models use {name})[/]")
            return
        models = installed_models(session.host)
        if models and name not in models:
            matches = [m for m in models if m.startswith(name)]
            if len(matches) == 1:
                name = matches[0]
            else:
                say(f"  [red]{name} is not downloaded.[/] Installed: {', '.join(models)}")
                say(f"  [dim]download it with: superserve models pull {name}[/]")
                return
        session.model = name
        say(f"  switched to [bold]{name}[/] for this chat "
             f"[dim](make it the default with: superserve models use {name})[/]")
        return
    if c == "/auto":
        state = getattr(session.confirm, "state", None)
        if state is None:
            say("  auto-approve is not available here")
            return
        state["allow_all"] = not state["allow_all"]
        if state["allow_all"]:
            say("  [yellow]auto-approve on:[/] commands and file changes run without asking")
        else:
            say("  auto-approve off: you will be asked before commands and file changes")
        return
    if c == "/accel":
        _accel_command(session, rest, say)
        return
    if c == "/animations":
        from . import config, ui
        on = ui.on_off(rest, ui.animations_on())
        if on is None:
            say("  [dim]/animations on, /animations off, or /animations to switch[/]")
            return
        config.set_value("animations", "true" if on else "false")
        say("  animations on" if on else "  animations off: no spinners or moving lines "
            "[dim](here and in the full-screen chat)[/]")
        return
    if c == "/transparent":
        say("  [dim]the inline chat always shows the terminal's own background; "
            "/transparent is for the full-screen chat[/]")
        return
    if c in ("/forcestop", "/unload"):
        force_stop_command(session.host, say)
        return
    if c in ("/limits", "/nolimits"):
        _limits_command(session, ["off"] if c == "/nolimits" else rest, say)
        return
    if c in ("/ref", "/reference", "/references"):
        from rich.markup import escape
        from . import references
        if rest and rest[0].lower() in ("clear", "none", "remove"):
            n = len(session.references)
            session.references = []
            say(f"  [dim]removed {n} reference{'s' * (n != 1)}[/]" if n else
                "  [dim]no references to remove[/]")
            return
        if rest and rest[0].lower() in ("list", "show"):
            if not session.references:
                say("  [dim]no references yet: copy an image and use /ref (or Ctrl+R)[/]")
            for n, ref in enumerate(session.references, 1):
                say(f"  ⎘ reference {escape(references.label(ref, n))}")
            return
        try:
            ref = session.add_reference(" ".join(rest) if rest else None)
        except references.RefError as e:
            say(f"  [red]couldn't add a reference: {escape(str(e))}[/]")
            return
        n = len(session.references)
        say(f"  ⎘ reference {escape(references.label(ref, n))} added: it goes with your next "
            "message [dim](/ref clear to remove)[/]")
        return
    if c == "/sessions":
        from . import config
        found = config.list_sessions(limit=15)
        if not found:
            say("  [dim]no saved conversations yet[/]")
            return
        try:
            from . import ui
            say(ui.sessions_table(found, session.cwd))
        except ImportError:
            for r in found:
                print(f"  {r['id']}  {r.get('title', '')}")
        say("  [dim]continue one with /resume <id>[/]")
        return
    if c == "/resume":
        from . import config
        if not rest:
            say("  usage: /resume <id>   (see /sessions)")
            return
        try:
            record = config.load_session(rest[0])
        except KeyError as e:
            from rich.markup import escape
            say(f"  [red]{escape(e.args[0])}[/]")
            return
        session.save()
        session.load(record)
        turns = sum(1 for m in record.get("messages", []) if m.get("role") == "user")
        say(f"  resumed [bold]{record.get('title', '')}[/] [dim]({turns} messages)[/]")
        return
    say(f"  unknown command {cmd!r} [dim](try /help)[/]")


def _limits_command(session, rest, say):
    """/limits [on|off]: the tool limits for this chat."""
    choice = rest[0].lower() if rest else ""
    if choice in ("off", "none", "disable", "unlimited"):
        session.unlimited = True
        session.save()
        say("  [yellow]tool limits off for this chat:[/] no cap on tool steps per message, "
            "no time limit on commands, and command output kept up to "
            f"{session.output_limit():,} characters (about half the context window). "
            "Esc or Ctrl+C still stops it. [dim]/limits on puts them back.[/]")
        return
    if choice in ("on", "default", "enable"):
        session.unlimited = False
        session.save()
        say(f"  tool limits back on: {MAX_AGENT_TURNS} tool steps per message, "
            f"{tools.TIMEOUT_SECONDS}s per command, {tools.MAX_COMMAND_OUTPUT:,} characters "
            "of output kept")
        return
    if choice:
        say("  [red]use /limits on or /limits off[/]")
        return
    if session.unlimited:
        say("  [yellow]tool limits are off for this chat[/] (no step cap, no command "
            "timeout). [dim]/limits on puts them back.[/]")
    else:
        say(f"  tool limits: {MAX_AGENT_TURNS} tool steps per message, "
            f"{tools.TIMEOUT_SECONDS}s per command, {tools.MAX_COMMAND_OUTPUT:,} characters "
            "of output kept. [dim]/limits off lifts them for this chat.[/]")


def _accel_command(session, rest, say):
    from . import accel
    from rich.markup import escape
    sub = rest[0].lower() if rest else ""
    if sub in accel.PROFILES:
        session.set_profile(sub)
        prof = accel.profile(sub)
        color = prof["color"]
        if accel.is_active(sub):
            say(f"  [bold {color}]⚡ {sub}[/]: {escape(prof['description'])} "
                f"[dim](helpers run on {escape(accel.helper_model())})[/]")
            say("  [dim]the agent can now hand work to helpers; the main model is unloaded "
                "while they run and loads again afterwards[/]")
        else:
            say(f"  [bold {color}]regular[/]: helpers off")
        say(f"  [dim]for this chat; make it the default with: superserve config set accel {sub}[/]")
        return
    if sub == "workflows":
        say("  [bold]workflows[/] [dim](phases run in order, steps in a phase in parallel)[/]")
        for line in accel.workflow_lines(session.profile):
            say(escape(line))
        return
    if sub == "project":
        session.project_agents = not session.project_agents
        where = accel.project_agents_dir(session.cwd)
        if session.project_agents:
            say(f"  project agents on: [dim]{escape(str(where)) if where else 'no .superserve/agents folder found'}[/]")
            say("  [yellow]these prompts come from the project's files; only use this in "
                "projects you trust[/]")
        else:
            say("  project agents off")
        return
    if sub and sub not in ("status", "agents"):
        say(f"  [red]unknown option {escape(sub)!r}[/] [dim](try: /accel regular | accelerated "
            "| turbo | status | workflows | project)[/]")
        return
    prof = accel.profile(session.profile)
    lines = accel.status_lines(session.profile, session.cwd, session.project_agents)
    say(f"  [bold {prof['color']}]{escape(lines[0])}[/]")
    for line in lines[1:]:
        say("  " + escape(line))
    say("  [dim]switch with /accel regular | accelerated | turbo · /accel workflows · "
        f"own agents: {escape(str(accel.user_agents_dir()))}/*.md[/]")


def _url_known(url, history):
    """True if the user or an earlier search/page mentioned this address."""
    url = str(url or "").strip().split("#", 1)[0].rstrip("/")
    if not url:
        return False
    for m in history:
        if m.get("role") in ("user", "tool") and url in str(m.get("content") or ""):
            return True
    return False


def _run_tool(host, name, args, cancel=None):
    """Run a tool; an image file given to read is read by a vision model."""
    from . import references
    if name == "read" and isinstance(args, dict) and references.is_image_path(args.get("path")):
        path = os.path.expanduser(str(args["path"]))
        if not os.path.isabs(path):
            path = os.path.abspath(path)
        try:
            return True, references.describe_file(host, path, cancel=cancel)
        except references.RefError as e:
            return False, f"Error: {e}"
    return tools.run_tool(name, args, cancel=cancel)


def _carry_out(actions, history, confirm, out, cancel):
    """Run the files and commands found in the last reply as that reply's tool
    calls, asking the user first like any tool call. After a refusal the
    rest is skipped."""
    message = history[-1]
    ids = [_new_call_id() for _ in actions]
    message["tool_calls"] = [{"id": i, "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in zip(ids, actions)]
    if out:
        out.line("↻ doing what the reply describes (you're asked first, as usual)", "dim")
    refused = False
    changed = set()
    for call_id, (name, args) in zip(ids, actions):
        if refused:
            output = "Skipped: the user declined the step before this one."
        else:
            if out:
                out.tool_call(name, args)
            if cancel:
                cancel.check()
            if confirm is None or confirm(name, args):
                if out:
                    out.wait(f"running {name}")
                ok, output = tools.run_tool(name, args, cancel=cancel)
                if out:
                    out.tool_result(name, ok, output)
                if name in ("write", "edit") and _succeeded(output):
                    changed.add(os.path.abspath(os.path.expanduser(args["path"])))
            else:
                if out:
                    out.declined()
                output = DECLINED_MESSAGE
                refused = True
        history.append({"role": "tool", "tool_call_id": call_id, "content": output})
    return changed


def _succeeded(output):
    return not str(output).startswith(("Error", "Refused", "Not applied", "Skipped"))


def _short(path):
    """A path for messages: relative when inside the working folder, else with ~."""
    rel = os.path.relpath(path)
    if not rel.startswith(".."):
        return rel
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path.startswith(home + os.sep) else path


def _check_changes(paths):
    """Problems in files the model changed, found without running the project:
    Python checks (as for helpers), JavaScript syntax (node --check), JSON,
    and stylesheets or scripts that no page in their folder uses, so changes
    to them can't show up."""
    import shutil
    import subprocess
    problems = []
    py = sorted(p for p in paths if p.endswith(".py"))
    if py:
        from . import accel
        problems += accel.check_python(py, os.getcwd())
    node = shutil.which("node")
    for path in sorted(paths):
        if not os.path.isfile(path) or "node_modules" in path.split(os.sep):
            continue
        name = os.path.basename(path)
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if ext == "json":
            try:
                json.loads(text)
            except ValueError as e:
                problems.append(f"{_short(path)}: not valid JSON ({e})")
        if ext in ("js", "mjs", "cjs") and node and not re.search(r"return\s*\(?\s*<\w|=>\s*\(?\s*<\w", text):
            try:
                r = subprocess.run([node, "--check", path], capture_output=True, text=True,
                                   timeout=15, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.TimeoutExpired):
                r = None
            if r is not None and r.returncode != 0:
                lines = r.stderr.splitlines()
                where = next((ln for ln in lines if ln.startswith(path + ":")), "")
                error = next((ln for ln in lines if re.match(r"\w*Error:", ln)), "a syntax error")
                line = where.rsplit(":", 1)[-1] if where else "?"
                problems.append(f"{_short(path)} line {line}: {error}")
        if ext in ("css", "js"):
            folder = os.path.dirname(path)
            try:
                others = os.listdir(folder)
            except OSError:
                continue
            pages = sorted(f for f in others if f.lower().endswith((".html", ".htm")))
            if not pages:
                continue
            used = False
            for f in others:
                if f == name or not f.lower().endswith((".html", ".htm", ".css", ".js", ".mjs")):
                    continue
                try:
                    with open(os.path.join(folder, f), encoding="utf-8", errors="replace") as fh:
                        if name in fh.read():
                            used = True
                            break
                except OSError:
                    pass
            if not used:
                tag = (f'<link rel="stylesheet" href="{name}">' if ext == "css"
                       else f'<script src="{name}"></script>')
                problems.append(f"{_short(path)} isn't used: {', '.join(pages)} doesn't link to it "
                                f"(no {tag}), so what's in it has no effect on the page")
    return problems


def _ask_user(args, ask, out):
    """Run an ask_user call: check the questions, ask, report back."""
    try:
        questions = tools.normalize_questions(args)
    except ValueError as e:
        output = f"Error: {e}"
        if out:
            out.tool_result("ask_user", False, output)
        return False, output
    answers = ask(questions) if ask else None
    output = tools.format_answers(questions, answers, can_ask=ask is not None)
    if out:
        out.tool_result("ask_user", True, output)
    return True, output


def chat_loop(model, host=DEFAULT_HOST, system=None, auto_approve=False, resume=None):
    """Run the interactive chat in the terminal (rich + prompt_toolkit)."""
    from . import config, ui

    from . import title

    def asking(fn):
        def wrapped(*args, **kwargs):
            with title.current().needs_you():
                return fn(*args, **kwargs)
        return wrapped

    session = ChatSession(
        model, host, system=system,
        confirm=make_confirm(auto_approve, input_fn=lambda _p="": asking(ui.ask_permission)(),
                             show_fn=ui.show_tool_request),
        ask=asking(ui.ask_questions),
    )
    if resume:
        session.load(resume)

    def toolbar():
        approve = ("<style fg='ansiyellow'>auto-approve on</style>" if session.auto_approve
                   else "asks before changes")
        from prompt_toolkit.formatted_text import HTML
        from html import escape
        from . import accel
        speed = ""
        if accel.is_active(session.profile):
            speed = (f" · <style fg='{accel.profile(session.profile)['color']}'>"
                     f"⚡ {session.profile}</style>")
        limits = (" · <style fg='ansiyellow'>no tool limits</style>"
                  if session.unlimited else "")
        n = len(session.references)
        if n:
            limits += f" · <style fg='ansicyan'>⎘ {n} reference{'s' * (n != 1)}</style>"
        return HTML(f" <b>{escape(session.model)}</b>{speed} · "
                    f"{escape(ui.short_path(session.cwd))}"
                    f" · {approve}{limits} · Alt+Enter new line · /help ")

    def add_images(paths):
        """References from pasted image files, or the clipboard (None)."""
        from rich.markup import escape
        from . import references
        added, lines = False, []
        for path in paths or [None]:
            try:
                ref = session.add_reference(path)
            except references.RefError as e:
                lines.append(f"  [yellow]couldn't add a reference:[/] {escape(str(e))}")
                continue
            added = True
            lines.append(f"  [cyan]⎘ {escape(references.label(ref, len(session.references)))}"
                         "[/] [dim]goes with your next message (/ref clear to remove)[/]")
        return added, lines

    prompt = ui.make_prompt(config.history_path(), toolbar, add_images)
    ui.welcome(session.model, session.cwd, auto_approve, resumed=resume)

    while True:
        try:
            text = prompt.prompt(ui.PROMPT_MESSAGE)
        except EOFError:
            break
        except KeyboardInterrupt:
            ui.console.print("  [dim](Ctrl+D or /exit to quit)[/]")
            continue

        text = text.strip()
        if not text and session.references:
            text = "(see the reference)"
        if not text:
            continue
        if text.startswith("/"):
            try:
                _handle_slash(text, session)
            except SystemExit:
                break
            continue

        before = len(session.history)
        session.history.append(session.user_message(text))
        out = ui.RichRenderer()
        turn_stats = {}
        verb = title.pick_verb(getattr(title.current(), "verb", None))
        title.current().verb = verb
        title.current().set(verb)
        try:
            with ui.safe_interrupts():
                reply = agent_turn(session.host, session.model, session.history,
                                   session.confirm, out, stats=turn_stats, ask=session.ask,
                                   delegate=session.delegate, nudge_edits=True,
                                   **session.turn_limits())
                out.end()
            runtime = model_runtime(session.host, session.model)
            line = ui.stats_line(turn_stats, runtime)
            if line:
                ui.console.print(line)
            if reply is None:
                ui.console.print("  [yellow]Hit the limit of tool steps for one message; "
                                 "say \"continue\" to keep going.[/]")
        except KeyboardInterrupt:
            out.end()  # Ctrl+C is back to normal here; end() just tidies up
            ui.console.print("  [dim]⏹ stopped[/]")
            del session.history[before:]  # forget the interrupted exchange
        except Exception as e:  # noqa: BLE001 - a broken reply mustn't end the chat
            out.end()
            from rich.markup import escape
            text = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
            ui.console.print(f"  [red]⚠ {escape(text)}[/]")
            del session.history[before:]  # drop the message so it can be retried
        title.current().set(None)
        session.save()
        ui.console.print()

    session.save()
    ui.console.print(f"[dim]bye · this chat is saved as {session.id}, "
                     f"continue it with: superserve chat -c[/]")


def ask_once(model, prompt, host=DEFAULT_HOST, system=None, auto_approve=False):
    """One-shot query with tools enabled; the answer goes to stdout.

    On a terminal the answer is rendered as markdown; when piped it is plain
    text. Without a terminal to ask on and without auto_approve, commands and
    file changes are declined rather than run unattended. Returns the reply."""
    history = []
    effective_system = system if system is not None else build_system()
    if effective_system:
        history.append({"role": "system", "content": effective_system})
    history.append({"role": "user", "content": prompt})
    import contextlib
    guard = contextlib.nullcontext()
    ask = None
    if sys.stdout.isatty() and sys.stdin.isatty():
        from . import ui
        ask = ui.ask_questions
    if sys.stdout.isatty():
        from . import ui
        out = ui.RichRenderer()
        confirm = make_confirm(auto_approve, input_fn=lambda _p="": ui.ask_permission(),
                               show_fn=ui.show_tool_request)
        guard = ui.safe_interrupts()
    else:
        out = _Renderer()
        confirm = make_confirm(auto_approve)
    try:
        with guard:
            reply = agent_turn(host, model, history, confirm, out, ask=ask)
    finally:
        out.end()
    return reply


if __name__ == "__main__":
    from . import config
    chat_loop(config.DEFAULT_MODEL)
