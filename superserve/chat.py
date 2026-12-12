"""Standalone interactive agent for SuperServe, no pi required.

A coding-assistant REPL that talks to the local Ollama server and can actually
run tools (bash, read, write, ls) and roam the filesystem, just like pi. It
exposes that tool set to the model, executes tool calls locally, feeds the
results back, and streams the final answer.
"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

from . import tools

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


def build_system(home=None, cwd=None):
    """Build the system prompt with the real home and working directory so the
    model stops guessing paths like /home/user. Pass explicit values in tests."""
    import os as _os
    home = home if home is not None else _os.path.expanduser("~")
    cwd = cwd if cwd is not None else _os.getcwd()
    return (
        "You are SuperServe, a helpful local AI coding assistant running entirely on "
        "this computer. You have tools to run shell commands and read/write files. "
        f"The user's home directory is \"{home}\" and the current working directory "
        f"is \"{cwd}\". When a path does not start with / or ~, assume it is relative "
        "to the working directory; if the user names a directory like 'Documents' "
        f"without a path, it usually means \"{home}/Documents\". "
        "Use tools when the user asks you to inspect or modify code, files, or the "
        "system. To change part of an existing file, use the edit tool rather than "
        "rewriting the whole file with write. The user may decline a tool call; if "
        "so, do not retry it, and ask what they would prefer instead. For ordinary "
        "questions, answer directly in text. After using a tool, briefly summarize "
        "what you did. Keep responses concise."
    )

# Reuse the proxy's detection of inline JSON tool calls, which Ollama sometimes
# emits in `content` instead of the structured `tool_calls` field.
from .proxy import looks_like_tool_call, parse_tool_call  # noqa: E402


def _c(*codes):
    """Return ANSI codes if stdout is a TTY, else empty strings."""
    if not sys.stdout.isatty():
        return ("", "")
    return ("".join(codes), RESET)


def _make_request(model, messages, tools_enabled, stream=True):
    """Build the request payload sent to Ollama's OpenAI-compatible API."""
    payload = {"model": model, "messages": messages, "stream": stream}
    if tools_enabled:
        payload["tools"] = tools.get_tool_definitions()
    return payload


def _open(url, payload):
    """POST JSON and return the open response, or raise RuntimeError."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode()).get("error", {}).get("message", str(e))
        except Exception:
            msg = str(e)
        raise RuntimeError(f"API error {e.code}: {msg}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach {url} ({e.reason}). Run `superserve up`.") from e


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
_TOOL_KEYS = ("name", "arguments", "parameters", "args")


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


def _stream_chat(url, payload, on_text=None, on_hold=None):
    """Send a streaming chat request; return a non-streaming-shaped response.

    Text is passed to on_text as it arrives (held back where it may be an
    inline tool call). Structured tool-call deltas are reassembled by index.
    The returned dict has the same shape as a "stream": false response, with
    any inline tool calls already moved into message.tool_calls."""
    streamer = _ContentStreamer(on_text, on_hold) if on_text else None
    content = []
    calls = {}
    with _open(url, payload) as resp:
        for event in _sse_events(resp):
            choices = event.get("choices") or [{}]
            delta = choices[0].get("delta") or {}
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
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                args = fn.get("arguments")
                if isinstance(args, (dict, list)):
                    args = json.dumps(args)
                slot["arguments"] += args or ""

    message = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        message["tool_calls"] = [
            {"id": c["id"] or _new_call_id(), "type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
            for _, c in sorted(calls.items())
        ]
    response = {"choices": [{"message": message}]}
    found = _extract_tool_calls(response)
    if streamer:
        # Inline tool-call JSON is cleared from content by _extract_tool_calls.
        streamer.finish(discard=bool(found) and message.get("content") is None)
    response["_calls"] = found
    return response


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
        calls = _all_inline_tool_calls(content)
        if calls:
            # Drop the tool-call JSON from visible content.
            message["content"] = None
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


def _new_call_id():
    """Unique id for a tool call the model did not give one."""
    return f"call_{uuid.uuid4().hex[:12]}"


def _all_inline_tool_calls(text):
    """Return a list of (name, args_json) for every {...} JSON tool call in text.

    Robust to markdown fences (```json ... ```) and prose surrounding the
    JSON, which the model sometimes emits."""
    calls = []
    # Find every '{' that could start a JSON object and parse it outward.
    rest = text
    start = rest.find("{")
    while start != -1:
        depth = 0
        end = None
        for i in range(start, len(rest)):
            if rest[i] == "{":
                depth += 1
            elif rest[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            break
        candidate = rest[start : end + 1]
        if looks_like_tool_call(candidate):
            try:
                calls.append(parse_tool_call(candidate))
            except Exception:
                pass
        rest = rest[end + 1 :]
        start = rest.find("{")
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


def make_confirm(auto_approve=False, input_fn=input, interactive=None):
    """Build a confirm(name, args) -> bool callback for agent_turn.

    Read-only tools always run. Mutating tools (bash, write, edit) need a yes
    from the user, unless auto_approve is set or they answer 'a' (allow all for
    the rest of this session). With no terminal to ask on, they are declined."""
    state = {"allow_all": auto_approve}
    if interactive is None:
        interactive = sys.stdin.isatty()

    def confirm(name, args):
        if name not in tools.MUTATING_TOOLS or state["allow_all"]:
            return True
        if not interactive:
            return False
        y, yr = _c(YELLOW + BOLD)
        print(f"\n  {y}SuperServe wants to{yr} {describe_call(name, args)}")
        while True:
            try:
                answer = input_fn("  Allow? [y]es / [n]o / [a]lways this session: ")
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
            if self._label is None:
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

    def line(self, text):
        with self._lock:
            self._clear()
            if not self.at_line_start:
                self.stream.write("\n")
            self.stream.write(text + "\n")
            self.stream.flush()
            self.at_line_start = True
            self.need_prefix = True

    def end(self):
        with self._lock:
            self._clear()
            self._thread = None  # stops the status thread
            if not self.at_line_start:
                self.stream.write("\n")
                self.at_line_start = True
            self.stream.flush()


def agent_turn(host, model, history, confirm=None, out=None):
    """Run one full agent cycle: model -> (tool loop) -> final text.

    Streams the model's text to `out` (a _Renderer) as it is generated, and
    reports tool calls there too. Appends assistant tool-call + tool-result
    message pairs to `history`, then returns the final assistant text (or
    None if capping out). `confirm` is called as confirm(name, args) before
    each tool runs; if it returns False the tool is skipped and the model is
    told the user declined. With no confirm callback every tool runs."""
    on_text = out.text if out else None
    on_hold = (lambda: out.wait("preparing a tool call")) if out else None
    say = out.line if out else (lambda text: print(text, flush=True))
    for _ in range(MAX_AGENT_TURNS):
        if out:
            out.wait("thinking")
        response = _stream_chat(f"{host}/v1/chat/completions",
                                _make_request(model, history, True), on_text, on_hold)
        calls = response["_calls"]
        if not calls:
            # No tool call: this is the final answer. Append assistant message.
            content = response["choices"][0]["message"].get("content") or ""
            history.append({"role": "assistant", "content": content})
            return content

        # Execute all tool calls found in this response, in order.
        for name, args, call_id in calls:
            say(f"  ⚙ {name} {json.dumps(args)}")
            history.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": call_id, "type": "function",
                         "function": {"name": name, "arguments": json.dumps(args)}}
                    ],
                }
            )
            if confirm is None or confirm(name, args):
                ok, output = tools.run_tool(name, args)
            else:
                say("  ✗ declined")
                output = DECLINED_MESSAGE
            history.append({"role": "tool", "tool_call_id": call_id, "content": output})
    return None  # hit the turn cap


def chat_loop(model, host=DEFAULT_HOST, system=None, auto_approve=False):
    """Run the interactive agent REPL."""
    confirm = make_confirm(auto_approve)
    history = []
    effective_system = system if system is not None else build_system()
    if effective_system:
        history.append({"role": "system", "content": effective_system})

    print()
    p, r = _c(GREEN + BOLD)
    print(f"{p}SuperServe agent{r} — model: {model}  (type /help, /exit or Ctrl+D)")
    if auto_approve:
        y, yr = _c(YELLOW)
        print(f"{y}auto-approve is on: commands and file changes run without asking{yr}")
    print()

    while True:
        try:
            cy, cyr = _c(CYAN)
            prompt_text = input(f"{cy}You{cyr} › ")
        except EOFError:
            print()
            g, gr = _c(GREEN)
            print(f"{g}bye{gr}")
            return
        except KeyboardInterrupt:
            print()
            continue

        prompt_text = prompt_text.strip()
        if not prompt_text:
            continue
        if prompt_text.startswith("/"):
            _handle_slash(prompt_text, history, model, confirm)
            continue

        before = len(history)
        history.append({"role": "user", "content": prompt_text})
        g, gr = _c(GREEN)
        out = _Renderer(prefix=f"{g}SuperServe{gr} › ")
        try:
            reply = agent_turn(host, model, history, confirm, out)
            if reply is None:
                out.line("  (Hit the agent turn limit; let me continue if you like.)")
        except KeyboardInterrupt:
            out.line("  (stopped)")
            del history[before:]  # forget the interrupted exchange
        except RuntimeError as e:
            out.line(f"  ⚠  {e}")
            del history[before:]  # drop the user message so they can retry
        out.end()
        print()


def _handle_slash(cmd, history, model, confirm=None):
    """Handle a /command in the agent REPL."""
    c = cmd.split()[0].lower()
    if c in ("/exit", "/quit", "/bye"):
        g, gr = _c(GREEN)
        print(f"{g}bye{gr}")
        sys.exit(0)
    if c == "/help":
        print(
            "  /help            show this help\n"
            "  /clear           clear the conversation\n"
            "  /model           show current model\n"
            "  /auto            toggle asking before commands and file changes\n"
            "  /exit, /quit     leave the chat\n"
            "  Ctrl+C while SuperServe is answering stops the reply\n"
        )
        return
    if c == "/clear":
        keep = history[:1] if history and history[0].get("role") == "system" else []
        history.clear()
        history.extend(keep)
        print("  conversation cleared")
        return
    if c == "/model":
        print(f"  model: {model}")
        return
    if c == "/auto":
        if confirm is None or not hasattr(confirm, "state"):
            print("  auto-approve is not available here")
            return
        confirm.state["allow_all"] = not confirm.state["allow_all"]
        if confirm.state["allow_all"]:
            print("  auto-approve on: commands and file changes run without asking")
        else:
            print("  auto-approve off: you will be asked before commands and file changes")
        return
    print(f"  unknown command {cmd!r} (try /help)")


def ask_once(model, prompt, host=DEFAULT_HOST, system=None, auto_approve=False):
    """One-shot query with tools enabled: print the final answer to stdout.

    Without a terminal (piped input) and without auto_approve, mutating tools
    are declined rather than run unattended."""
    history = []
    effective_system = system if system is not None else build_system()
    if effective_system:
        history.append({"role": "system", "content": effective_system})
    history.append({"role": "user", "content": prompt})
    out = _Renderer()
    agent_turn(host, model, history, make_confirm(auto_approve), out)
    out.end()


if __name__ == "__main__":
    chat_loop("qwen2.5-coder:14b")